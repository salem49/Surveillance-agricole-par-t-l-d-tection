"""Deterministic training loop. Real training is gated by scientific approval."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader

from src.config import get, path_of
from src.errors import QualityGateError
from src.fusion.metrics import mae
from src.training.data import MultimodalCSVDataset, Standardizer
from src.training.models import build_model

VARIANTS = ("image_only", "tabular_only", "simple_fusion", "selected_fusion")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _guard(cfg, smoke_test_only):
    if smoke_test_only:
        cfg_path = Path(cfg["_config_path"]).resolve()
        expected = (Path(__file__).resolve().parents[2] / "configs" / "params.sample.yaml").resolve()
        if cfg_path != expected:
            raise QualityGateError("Le smoke test synthétique exige exactement configs/params.sample.yaml")
        for key in ("paths.processed", "paths.reports", "paths.manifests"):
            try:
                path_of(cfg, key).resolve().relative_to(
                    (Path(__file__).resolve().parents[2] / "tests" / "fixtures").resolve()
                )
            except ValueError:
                raise QualityGateError(f"Le smoke test refuse un chemin hors tests/fixtures : {key}") from None
        return
    if not get(cfg, "training.scientific_data_approved", False):
        raise QualityGateError(
            "Entraînement bloqué : scientific_data_approved doit rester false "
            "tant que les données réelles ne sont pas validées"
        )
    if get(cfg, "project.name", "").endswith("sample"):
        raise QualityGateError("Entraînement scientifique interdit sur le profil synthétique sample")
    gate = path_of(cfg, "paths.reports") / "stage_stats" / "intermodal.json"
    gate_data = json.loads(gate.read_text(encoding="utf-8")) if gate.exists() else {}
    if not gate.exists() or gate_data.get("status") == "failed" or int(gate_data.get("rows", 0)) < 1:
        raise QualityGateError("Entraînement bloqué : contrôle intermodal absent ou en échec")


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _fit_variant(name, seed, train, val, cfg, image_scaler, tab_scaler, y_mean, y_scale, output, device,
                 on_epoch=None, freeze_encoders=False, missing_embeddings=True):
    train_img = image_scaler.transform(train.image)
    train_tab = tab_scaler.transform(train.tabular)
    val_img = image_scaler.transform(val.image)
    val_tab = tab_scaler.transform(val.tabular)
    train_y = (train.targets - y_mean) / y_scale
    train.standardize(image_scaler, tab_scaler, y_mean, y_scale)
    val.standardize(image_scaler, tab_scaler, y_mean, y_scale)
    loader = DataLoader(
        train,
        batch_size=min(get(cfg, "training.batch_size"), len(train_y)),
        shuffle=True,
        num_workers=get(cfg, "training.num_workers"),
        generator=torch.Generator().manual_seed(seed),
    )
    model = build_model(
        name,
        train_img.shape[1],
        train_tab.shape[1],
        get(cfg, "fusion.hidden"),
        get(cfg, "model.latent_dim"),
        get(cfg, "model.dropout"),
        missing_embeddings=missing_embeddings,
    ).to(device)
    if freeze_encoders and name == "selected_fusion":
        for param in model.image_encoder.parameters():
            param.requires_grad = False
        for param in model.tabular_encoder.parameters():
            param.requires_grad = False
    opt = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=get(cfg, "training.learning_rate"),
        weight_decay=get(cfg, "training.weight_decay"),
    )
    loss_fn = torch.nn.MSELoss()
    best, stale, best_state, history = float("inf"), 0, None, []
    start = time.perf_counter()
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    vx = torch.from_numpy(val_img).to(device)
    vt = torch.from_numpy(val_tab).to(device)
    vm = torch.from_numpy(val.masks).to(device)
    for epoch in range(1, get(cfg, "training.epochs") + 1):
        model.train()
        losses = []
        for batch in loader:
            xi, xt, mask, target = batch["image"], batch["tabular"], batch["mask"], batch["target"]
            xi, xt, mask, target = xi.to(device), xt.to(device), mask.to(device), target.to(device)
            drop = get(cfg, "training.modality_dropout")
            if drop:
                random_mask = torch.ones_like(mask, dtype=torch.bool)
                complete = mask.all(dim=1)
                random_mask[complete] = torch.rand((int(complete.sum()), 2), device=device) >= drop
                both_missing = complete & ~random_mask.any(dim=1)
                random_mask[both_missing, torch.randint(0, 2, (int(both_missing.sum()),), device=device)] = True
                mask = mask * random_mask.float()
            opt.zero_grad(set_to_none=True)
            pred = model(xi, xt, mask)
            loss = loss_fn(pred, target)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
            peak_rss = max(peak_rss, process.memory_info().rss)
        model.eval()
        with torch.no_grad():
            val_pred = model(vx, vt, vm).cpu().numpy() * y_scale + y_mean
        val_mae = mae(val.targets.astype(float), val_pred.astype(float))
        history.append({
            "epoch": epoch,
            "train_mse_normalized": float(np.mean(losses)),
            "val_mae_target_units": val_mae,
        })
        if on_epoch is not None:
            on_epoch(epoch, val_mae)
        if val_mae < best:
            best, stale = val_mae, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= get(cfg, "training.early_stopping_patience"):
                break
    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - start
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "variant": name,
        "state_dict": model.state_dict(),
        "n_image": train_img.shape[1],
        "n_tabular": train_tab.shape[1],
        "hidden": get(cfg, "fusion.hidden"),
        "latent": get(cfg, "model.latent_dim"),
        "dropout": get(cfg, "model.dropout"),
        "image_mean": image_scaler.mean,
        "image_scale": image_scaler.scale,
        "tabular_mean": tab_scaler.mean,
        "tabular_scale": tab_scaler.scale,
        "target_mean": float(y_mean),
        "target_scale": float(y_scale),
        "seed": seed,
        "history": history,
    }
    torch.save(checkpoint, output / f"{name}.pt")
    return {
        "variant": name,
        "seed": seed,
        "best_val_mae_target_units": best,
        "epochs": len(history),
        "training_seconds": elapsed,
        "peak_rss_bytes_sampled": peak_rss,
        "peak_cuda_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if str(device).startswith("cuda") else None
        ),
        "checkpoint": str(output / f"{name}.pt"),
    }


def val_scenario_maes(model, val, image_scaler, tab_scaler, y_mean, y_scale, device):
    """MAE sur validation pour les scénarios complet et modalités manquantes (jamais sur test)."""
    vx = torch.from_numpy(image_scaler.transform(val.image).astype(np.float32)).to(device)
    vt = torch.from_numpy(tab_scaler.transform(val.tabular).astype(np.float32)).to(device)
    masks = {
        "both": val.masks.copy(),
        "image_missing": np.tile([0.0, 1.0], (len(val), 1)).astype(np.float32),
        "tabular_missing": np.tile([1.0, 0.0], (len(val), 1)).astype(np.float32),
    }
    out = {}
    model.eval()
    with torch.no_grad():
        for scenario, scenario_mask in masks.items():
            mask = torch.from_numpy((scenario_mask * val.masks).astype(np.float32)).to(device)
            pred = model(vx, vt, mask).cpu().numpy() * y_scale + y_mean
            out[scenario] = mae(val.targets.astype(float), pred.astype(float))
    return out


def train(cfg, smoke_test_only=False):
    _guard(cfg, smoke_test_only)
    seeds = get(cfg, "training.seeds")
    processed = path_of(cfg, "paths.processed")
    image_features = get(cfg, "fusion.image_features")
    tabular_features = get(cfg, "fusion.tabular_features")
    target = get(cfg, "fusion.target")
    train_data = MultimodalCSVDataset(processed / "train.csv", image_features, tabular_features, target)
    val_data = MultimodalCSVDataset(processed / "val.csv", image_features, tabular_features, target)
    if len(train_data) < 2 or len(val_data) < 1:
        raise QualityGateError("Train exige au moins deux observations et validation au moins une")
    if not train_data.masks[:, 0].any() or not train_data.masks[:, 1].any():
        raise QualityGateError("Chaque baseline exige au moins une modalité correspondante présente dans train")
    image_scaler = Standardizer().fit(train_data.image[train_data.masks[:, 0] == 1])
    tab_scaler = Standardizer().fit(train_data.tabular[train_data.masks[:, 1] == 1])
    y_mean = float(train_data.targets.mean())
    y_scale = float(train_data.targets.std()) or 1.0
    device = get(cfg, "training.device")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise QualityGateError("CUDA configuré mais indisponible")
    out = path_of(cfg, "paths.reports") / "models"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in seeds:
        _seed(seed)
        seed_out = out / f"seed_{seed}"
        for variant in VARIANTS:
            _seed(seed)
            results.append(
                _fit_variant(
                    variant, seed, train_data, val_data, cfg,
                    image_scaler, tab_scaler, y_mean, y_scale, seed_out, device,
                )
            )
    config_path = Path(cfg["_config_path"])
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    lock_path = Path(__file__).resolve().parents[2] / "dvc.lock"
    payload = {
        "synthetic_test_only": bool(smoke_test_only),
        "scientific_evaluation": not smoke_test_only,
        "seeds": seeds,
        "device": device,
        "train_rows": len(train_data),
        "val_rows": len(val_data),
        "train_sha256": _sha(processed / "train.csv"),
        "val_sha256": _sha(processed / "val.csv"),
        "config_sha256": _sha(config_path),
        "git_commit": commit,
        "dvc_lock_sha256": _sha(lock_path) if lock_path.exists() else None,
        "author": get(cfg, "training.author"),
        "variants": results,
    }
    reports = path_of(cfg, "paths.reports")
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "training_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    with (reports / "training_curves.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["seed", "variant", "epoch", "train_mse_normalized", "val_mae_target_units"])
        for item in results:
            for row in torch.load(item["checkpoint"], map_location="cpu", weights_only=False)["history"]:
                writer.writerow([
                    item["seed"], item["variant"], row["epoch"],
                    row["train_mse_normalized"], row["val_mae_target_units"],
                ])
    try:
        import mlflow

        mlflow.set_tracking_uri(get(cfg, "training.tracking_uri"))
        mlflow.set_experiment(get(cfg, "training.tracking_experiment"))
        with mlflow.start_run(run_name="smoke-synthetic" if smoke_test_only else "task4-training"):
            mlflow.set_tags({
                "synthetic_test_only": str(bool(smoke_test_only)).lower(),
                "scientific_evaluation": str(not smoke_test_only).lower(),
            })
            mlflow.log_params({
                "seeds": ",".join(map(str, seeds)),
                "batch_size": get(cfg, "training.batch_size"),
                "epochs": get(cfg, "training.epochs"),
                "learning_rate": get(cfg, "training.learning_rate"),
                "variants": ",".join(VARIANTS),
            })
            mlflow.set_tag("author", get(cfg, "training.author"))
            mlflow.set_tag("git_commit", commit or "unknown")
            mlflow.set_tag("train_sha256", payload["train_sha256"])
            mlflow.set_tag("val_sha256", payload["val_sha256"])
            mlflow.set_tag("config_sha256", payload["config_sha256"])
            mlflow.set_tag("dvc_lock_sha256", payload["dvc_lock_sha256"] or "unavailable")
            for variant in results:
                history = torch.load(
                    variant["checkpoint"], map_location="cpu", weights_only=False
                )["history"]
                for row in history:
                    mlflow.log_metric(
                        f"seed_{variant['seed']}.{variant['variant']}.train_mse_normalized",
                        row["train_mse_normalized"], step=row["epoch"],
                    )
                    mlflow.log_metric(
                        f"seed_{variant['seed']}.{variant['variant']}.val_mae_target_units",
                        row["val_mae_target_units"], step=row["epoch"],
                    )
            mlflow.log_artifacts(str(reports), artifact_path="reports")
            mlflow.log_artifacts(str(out), artifact_path="checkpoints")
    except ImportError as exc:
        raise QualityGateError("MLflow requis pour le suivi d'entraînement") from exc
    return payload
