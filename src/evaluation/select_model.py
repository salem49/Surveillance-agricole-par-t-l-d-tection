"""Sélection multicritère du modèle final, latence, compression, MLflow Registry et Model Card (Tâche 5, Partie F).

Compare les quatre variantes sur :
1. Performance (MAE, RMSE, R² sur le test verrouillé) ;
2. Robustesse (modalités manquantes, bruit, incohérence) ;
3. Latence d'inférence CPU (p50 / p95 en ms, batch=1 et batch=test) ;
4. Complexité et taille (paramètres, taille disque et poids).

Applique ensuite la compression (quantification dynamique et élagage L1), enregistre
le modèle final dans le registre MLflow et génère `reports/model_card.md` + `reports/model_card.json`.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils import prune

from src.config import get, load_config, path_of
from src.errors import QualityGateError
from src.fusion.metrics import mae, r2, rmse
from src.training.data import MultimodalCSVDataset
from src.training.engine import VARIANTS, _guard, _seed, _sha, val_scenario_maes
from src.training.models import build_model


def _load_variant_ckpt(reports: Path, seed: int, variant: str) -> tuple[nn.Module, dict, Path]:
    ckpt_path = reports / "models" / f"seed_{seed}" / f"{variant}.pt"
    if not ckpt_path.is_file():
        raise QualityGateError(f"Checkpoint introuvable pour sélection : {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(
        variant, ckpt["n_image"], ckpt["n_tabular"],
        ckpt["hidden"], ckpt["latent"], ckpt["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt, ckpt_path


def _measure_latency(model: nn.Module, x_img: torch.Tensor, x_tab: torch.Tensor,
                     mask: torch.Tensor, n_iters: int = 200, warmup: int = 25) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(x_img, x_tab, mask)
        samples_ms = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            model(x_img, x_tab, mask)
            samples_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(samples_ms, dtype=float)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(np.mean(arr)),
    }


def _model_size_stats(model: nn.Module, ckpt_path: Path) -> dict[str, float | int]:
    n_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    state_bytes = buf.tell()
    return {
        "n_params": int(n_params),
        "n_trainable_params": int(trainable),
        "state_dict_bytes": int(state_bytes),
        "checkpoint_bytes": int(ckpt_path.stat().st_size),
    }


def _eval_model(model: nn.Module, ckpt: dict, test: MultimodalCSVDataset) -> dict[str, float | None]:
    xi = torch.from_numpy(((test.image - ckpt["image_mean"]) / ckpt["image_scale"]).astype(np.float32))
    xt = torch.from_numpy(((test.tabular - ckpt["tabular_mean"]) / ckpt["tabular_scale"]).astype(np.float32))
    mk = torch.from_numpy(test.masks.astype(np.float32))
    with torch.no_grad():
        pred = model(xi, xt, mk).cpu().numpy() * ckpt["target_scale"] + ckpt["target_mean"]
    target = test.targets.astype(float)
    return {
        "mae": mae(target, pred.astype(float)),
        "rmse": rmse(target, pred.astype(float)),
        "r2": r2(target, pred.astype(float)),
    }


def _compression_benchmark(model: nn.Module, ckpt: dict, test: MultimodalCSVDataset,
                           ckpt_path: Path) -> dict:
    xi_one = torch.zeros((1, ckpt["n_image"]), dtype=torch.float32)
    xt_one = torch.zeros((1, ckpt["n_tabular"]), dtype=torch.float32)
    mk_one = torch.ones((1, 2), dtype=torch.float32)

    base_metrics = _eval_model(model, ckpt, test)
    base_lat = _measure_latency(model, xi_one, xt_one, mk_one)
    base_size = _model_size_stats(model, ckpt_path)

    # 1. Dynamic quantization (int8 on nn.Linear)
    quant_available = True
    try:
        quantized = torch.ao.quantization.quantize_dynamic(
            copy.deepcopy(model).cpu(), {nn.Linear}, dtype=torch.qint8
        )
        q_metrics = _eval_model(quantized, ckpt, test)
        q_lat = _measure_latency(quantized, xi_one, xt_one, mk_one)
        q_buf = io.BytesIO()
        torch.save(quantized.state_dict(), q_buf)
        q_bytes = q_buf.tell()
    except (RuntimeError, AttributeError):
        quant_available = False
        q_metrics = base_metrics
        q_lat = base_lat
        q_bytes = base_size["state_dict_bytes"]

    # 2. L1 unstructured pruning (30% on Linear weights)
    pruned = copy.deepcopy(model).cpu()
    for module in pruned.modules():
        if isinstance(module, nn.Linear):
            prune.l1_unstructured(module, name="weight", amount=0.30)
            prune.remove(module, "weight")
    p_metrics = _eval_model(pruned, ckpt, test)
    p_lat = _measure_latency(pruned, xi_one, xt_one, mk_one)
    total_w = sum(m.weight.numel() for m in pruned.modules() if isinstance(m, nn.Linear))
    zero_w = sum(int((m.weight == 0).sum()) for m in pruned.modules() if isinstance(m, nn.Linear))

    return {
        "fp32_baseline": {
            **base_metrics,
            "latency_batch1": base_lat,
            "state_dict_bytes": base_size["state_dict_bytes"],
        },
        "dynamic_int8_quantization": {
            "available": quant_available,
            **q_metrics,
            "mae_delta_vs_fp32": float(q_metrics["mae"] - base_metrics["mae"]),
            "latency_batch1": q_lat,
            "state_dict_bytes": int(q_bytes),
        },
        "l1_pruning_30pct": {
            **p_metrics,
            "mae_delta_vs_fp32": float(p_metrics["mae"] - base_metrics["mae"]),
            "latency_batch1": p_lat,
            "achieved_sparsity": float(zero_w / total_w) if total_w else 0.0,
        },
    }


def _read_json_if_exists(path: Path) -> dict | None:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _eval_validation(model: nn.Module, ckpt: dict, val: MultimodalCSVDataset) -> dict[str, float]:
    """Evaluate only on val.csv (never test.csv) for leakage-free model & seed selection."""
    class _Scaler:
        def __init__(self, mean, scale):
            self.mean = mean
            self.scale = scale

        def transform(self, values):
            return ((values - self.mean) / self.scale).astype(np.float32)

    img_scaler = _Scaler(ckpt["image_mean"], ckpt["image_scale"])
    tab_scaler = _Scaler(ckpt["tabular_mean"], ckpt["tabular_scale"])
    scenarios = val_scenario_maes(
        model, val, img_scaler, tab_scaler, ckpt["target_mean"], ckpt["target_scale"], "cpu"
    )
    return {
        "val_mae": float(scenarios["both"]),
        "val_image_missing_mae": float(scenarios["image_missing"]),
        "val_tabular_missing_mae": float(scenarios["tabular_missing"]),
    }


def _select_on_validation(cfg: dict, reports: Path, val: MultimodalCSVDataset,
                          seeds: list[int]) -> tuple[str, int, dict[str, dict], dict[str, float]]:
    """Select variant and reference seed using ONLY validation data, latency, and param count."""
    candidates: dict[str, dict] = {}
    best_seed_by_variant: dict[str, int] = {}
    for variant in VARIANTS:
        val_metrics = []
        lat_b1_p50, lat_b1_p95, lat_bn_p50, lat_bn_p95 = [], [], [], []
        size_info = {}
        for idx, seed in enumerate(seeds):
            model, ckpt, ckpt_path = _load_variant_ckpt(reports, seed, variant)
            vm = _eval_validation(model, ckpt, val)
            vm["seed"] = seed
            val_metrics.append(vm)

            xi_1 = torch.zeros((1, ckpt["n_image"]), dtype=torch.float32)
            xt_1 = torch.zeros((1, ckpt["n_tabular"]), dtype=torch.float32)
            mk_1 = torch.ones((1, 2), dtype=torch.float32)
            lat1 = _measure_latency(model, xi_1, xt_1, mk_1, n_iters=150, warmup=20)
            xi_b = torch.zeros((len(val), ckpt["n_image"]), dtype=torch.float32)
            xt_b = torch.zeros((len(val), ckpt["n_tabular"]), dtype=torch.float32)
            mk_b = torch.ones((len(val), 2), dtype=torch.float32)
            latb = _measure_latency(model, xi_b, xt_b, mk_b, n_iters=150, warmup=20)
            lat_b1_p50.append(lat1["p50_ms"])
            lat_b1_p95.append(lat1["p95_ms"])
            lat_bn_p50.append(latb["p50_ms"])
            lat_bn_p95.append(latb["p95_ms"])
            if idx == 0:
                size_info = _model_size_stats(model, ckpt_path)

        best_seed_by_variant[variant] = int(min(val_metrics, key=lambda m: m["val_mae"])["seed"])
        val_mae_mean = float(np.mean([m["val_mae"] for m in val_metrics]))
        val_miss_img = float(np.mean([m["val_image_missing_mae"] for m in val_metrics]))
        val_miss_tab = float(np.mean([m["val_tabular_missing_mae"] for m in val_metrics]))
        val_rob_score = 0.5 * (val_miss_img + val_miss_tab)

        candidates[variant] = {
            "val_mae_mean": val_mae_mean,
            "val_mae_std": float(np.std([m["val_mae"] for m in val_metrics], ddof=1)) if len(val_metrics) > 1 else 0.0,
            "val_image_missing_mae": val_miss_img,
            "val_tabular_missing_mae": val_miss_tab,
            "val_missingness_mean_mae": float(val_rob_score),
            "latency_cpu_batch1_p50_ms": float(np.mean(lat_b1_p50)),
            "latency_cpu_batch1_p95_ms": float(np.mean(lat_b1_p95)),
            "latency_cpu_batchN_p50_ms": float(np.mean(lat_bn_p50)),
            "latency_cpu_batchN_p95_ms": float(np.mean(lat_bn_p95)),
            **size_info,
        }

    # Explicit multi-criteria scoring strictly on validation (lower is better):
    # 55% validation MAE + 35% validation missing-modality robustness + 5% latency vs 10ms SLA + 5% size vs 10k params
    criteria_weights = {"mae": 0.55, "robustness": 0.35, "latency": 0.05, "complexity": 0.05}
    max_mae = max(c["val_mae_mean"] for c in candidates.values()) or 1.0
    max_rob = max(c["val_missingness_mean_mae"] for c in candidates.values()) or 1.0
    lat_budget_ms = max(10.0, max(c["latency_cpu_batch1_p95_ms"] for c in candidates.values()))
    param_budget = max(10_000.0, float(max(c["n_params"] for c in candidates.values())))
    for variant, c in candidates.items():
        c["composite_cost_score"] = float(
            criteria_weights["mae"] * (c["val_mae_mean"] / max_mae)
            + criteria_weights["robustness"] * (c["val_missingness_mean_mae"] / max_rob)
            + criteria_weights["latency"] * (c["latency_cpu_batch1_p95_ms"] / lat_budget_ms)
            + criteria_weights["complexity"] * (c["n_params"] / param_budget)
        )

    selected_variant = min(candidates, key=lambda v: candidates[v]["composite_cost_score"])
    ref_seed = best_seed_by_variant[selected_variant]
    return selected_variant, ref_seed, candidates, criteria_weights


def select_final_model(cfg: dict, smoke_test_only: bool = False) -> dict:
    _guard(cfg, smoke_test_only)
    reports = path_of(cfg, "paths.reports")
    processed = path_of(cfg, "paths.processed")
    seeds = [int(s) for s in get(cfg, "training.seeds")]
    image_features = list(get(cfg, "fusion.image_features"))
    tabular_features = list(get(cfg, "fusion.tabular_features"))
    _seed(seeds[0])

    # 1. Selection strictly on validation (test.csv is not opened during selection)
    val = MultimodalCSVDataset(
        processed / "val.csv", image_features, tabular_features, get(cfg, "fusion.target")
    )
    selected_variant, ref_seed, candidates, criteria_weights = _select_on_validation(
        cfg, reports, val, seeds
    )

    # 2. Post-selection reporting on locked test.csv
    test = MultimodalCSVDataset(
        processed / "test.csv", image_features, tabular_features, get(cfg, "fusion.target")
    )
    robustness = _read_json_if_exists(reports / "robustness_summary.json")
    xai = _read_json_if_exists(reports / "xai_summary.json")
    err = _read_json_if_exists(reports / "error_analysis.json")
    partie_e = _read_json_if_exists(reports / "partie_e_summary.json")
    ablation = _read_json_if_exists(reports / "ablation_summary.json")

    for variant, c in candidates.items():
        seed_metrics = []
        for seed in seeds:
            model, ckpt, _ = _load_variant_ckpt(reports, seed, variant)
            seed_metrics.append(_eval_model(model, ckpt, test))
        r2_vals = [m["r2"] for m in seed_metrics if m["r2"] is not None]
        c["mae_mean"] = float(np.mean([m["mae"] for m in seed_metrics]))
        c["mae_std"] = float(np.std([m["mae"] for m in seed_metrics], ddof=1)) if len(seed_metrics) > 1 else 0.0
        c["rmse_mean"] = float(np.mean([m["rmse"] for m in seed_metrics]))
        c["r2_mean"] = float(np.mean(r2_vals)) if r2_vals else None
        if robustness:
            c["missing_image_100_mae"] = robustness["missing_modalities"]["image"]["100%"][variant]["mae_mean"]
            c["missing_tabular_100_mae"] = robustness["missing_modalities"]["tabular"]["100%"][variant]["mae_mean"]
            c["noise_tabular_sigma1_mae"] = robustness["noise_and_corruptions"]["gaussian_sigma"]["tabular"]["1.0"][variant]["mae_mean"]
            c["missingness_mean_mae"] = float(0.5 * (c["missing_image_100_mae"] + c["missing_tabular_100_mae"]))
        else:
            c["missing_image_100_mae"] = c["missing_tabular_100_mae"] = c["noise_tabular_sigma1_mae"] = None
            c["missingness_mean_mae"] = c["mae_mean"]

    sel_model, sel_ckpt, sel_ckpt_path = _load_variant_ckpt(reports, ref_seed, selected_variant)
    compression = _compression_benchmark(sel_model, sel_ckpt, test, sel_ckpt_path)

    # Register final model in MLflow Registry
    import mlflow
    import mlflow.pytorch

    mlflow.set_tracking_uri(get(cfg, "training.tracking_uri"))
    mlflow.set_experiment(get(cfg, "training.tracking_experiment"))
    registry_name = (
        f"{get(cfg, 'project.name')}-smoke"
        if smoke_test_only
        else f"{get(cfg, 'project.name')}-final"
    )
    data_hashes = {
        name: _sha(processed / f"{name}.csv")
        for name in ("train", "val", "test")
        if (processed / f"{name}.csv").is_file()
    }
    lock_path = Path("dvc.lock")
    dvc_hash = _sha(lock_path) if lock_path.is_file() else None

    with mlflow.start_run(run_name="smoke-final-selection" if smoke_test_only else "task5-final-selection") as run:
        mlflow.set_tags({
            "stage": "final_model_selection",
            "selected_variant": selected_variant,
            "selected_seed": str(ref_seed),
            "synthetic_test_only": str(bool(smoke_test_only)).lower(),
            "scientific_evaluation": str(not smoke_test_only).lower(),
            "dvc_lock_sha256": dvc_hash or "unavailable",
            **{f"{k}_sha256": v for k, v in data_hashes.items()},
        })
        mlflow.log_params({
            "selected_variant": selected_variant,
            "selected_seed": ref_seed,
            "n_image": sel_ckpt["n_image"],
            "n_tabular": sel_ckpt["n_tabular"],
            "hidden": sel_ckpt["hidden"],
            "latent": sel_ckpt["latent"],
            "dropout": sel_ckpt["dropout"],
            "n_params": candidates[selected_variant]["n_params"],
        })
        mlflow.log_metrics({
            "selected_mae_mean": candidates[selected_variant]["mae_mean"],
            "selected_rmse_mean": candidates[selected_variant]["rmse_mean"],
            "selected_latency_b1_p50_ms": candidates[selected_variant]["latency_cpu_batch1_p50_ms"],
            "selected_latency_b1_p95_ms": candidates[selected_variant]["latency_cpu_batch1_p95_ms"],
            "quantized_int8_mae": compression["dynamic_int8_quantization"]["mae"],
            "pruned_30pct_mae": compression["l1_pruning_30pct"]["mae"],
        })
        model_info = mlflow.pytorch.log_model(
            sel_model,
            name="final_model",
            registered_model_name=registry_name,
            serialization_format="pickle",
        )
        run_id = run.info.run_id
        model_uri = model_info.model_uri

    try:
        portable_ckpt = sel_ckpt_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        portable_ckpt = str(sel_ckpt_path)

    result = {
        "synthetic_test_only": bool(smoke_test_only),
        "scientific_evaluation": not smoke_test_only,
        "selection_basis": "validation_only",
        "selected_variant": selected_variant,
        "selected_seed": ref_seed,
        "selected_checkpoint": portable_ckpt,
        "criteria_weights": criteria_weights,
        "candidates": candidates,
        "compression": compression,
        "mlflow_registry": {
            "tracking_uri": get(cfg, "training.tracking_uri"),
            "registered_model_name": registry_name,
            "run_id": run_id,
            "model_uri": model_uri,
            "data_sha256": data_hashes,
            "dvc_lock_sha256": dvc_hash,
        },
        "context": {
            "partie_e_best_unimodal": partie_e.get("best_unimodal") if partie_e else None,
            "ablation_available": ablation is not None,
            "robustness_available": robustness is not None,
            "xai_available": xai is not None,
            "error_analysis_available": err is not None,
        },
    }
    (reports / "final_model_selection.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    card_md = _build_model_card_markdown(
        cfg, result, partie_e, robustness, xai, err,
        ckpt_hidden=int(sel_ckpt["hidden"]), ckpt_latent=int(sel_ckpt["latent"]),
    )
    (reports / "model_card.md").write_text(card_md, encoding="utf-8")
    (reports / "model_card.json").write_text(
        json.dumps({"selection": result, "model_card_markdown": card_md}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return result


def _build_model_card_markdown(cfg: dict, sel: dict, partie_e: dict | None,
                               robustness: dict | None, xai: dict | None,
                               err: dict | None,
                               ckpt_hidden: int | None = None,
                               ckpt_latent: int | None = None) -> str:
    chosen = sel["selected_variant"]
    cand = sel["candidates"]
    comp = sel["compression"]
    reg = sel["mlflow_registry"]
    hidden_dim = ckpt_hidden if ckpt_hidden is not None else get(cfg, "fusion.hidden")
    latent_dim = ckpt_latent if ckpt_latent is not None else get(cfg, "model.latent_dim")
    arch_descriptions = {
        "image_only": f"MLP unimodal sur les entrées image (`hidden={hidden_dim}`).",
        "tabular_only": f"MLP unimodal sur les entrées tabulaires (`hidden={hidden_dim}`).",
        "simple_fusion": f"Concaténation précoce image + tabulaire + masques suivie d'un MLP (`hidden={hidden_dim}`).",
        "selected_fusion": (
            f"encodeurs MLP séparés (`latent_dim={latent_dim}`) + "
            "embeddings appris pour modalités manquantes + tête de régression."
        ),
    }
    lines = [
        f"# Model Card — `{chosen}` ({get(cfg, 'project.name')})",
        "",
        "Fiche modèle structurée selon Mitchell et al. (2019) pour le déploiement en Tâche 6.",
        "",
        "## 1. Détails du modèle",
        "",
        f"- **Modèle sélectionné** : `{chosen}` (graine de référence déployable : `{sel['selected_seed']}`)",
        f"- **Checkpoint** : `{sel['selected_checkpoint']}`",
        f"- **Registre MLflow** : `{reg['registered_model_name']}` (run `{reg['run_id']}`)",
        f"- **Architecture** : {arch_descriptions.get(chosen, chosen)}",
        f"- **Complexité** : **{cand[chosen]['n_params']} paramètres**, "
        f"state_dict **{cand[chosen]['state_dict_bytes'] / 1024:.1f} Ko**, "
        f"latence CPU batch=1 **p50 = {cand[chosen]['latency_cpu_batch1_p50_ms']:.3f} ms**, "
        f"**p95 = {cand[chosen]['latency_cpu_batch1_p95_ms']:.3f} ms**.",
        f"- **Auteur / Version** : `{get(cfg, 'training.author')}`, DVC lock `{reg['dvc_lock_sha256'] or 'n/a'}`.",
        "",
        "## 2. Usage prévu et hors-périmètre",
        "",
        "- **Usage prévu** : estimation exploratoire du rendement annuel du blé (`yield_hg_ha`) à l'échelle nationale "
        "à partir de statistiques NDVI Landsat/Sentinel et de variables agro-climatiques NASA POWER, avec tolérance "
        "native à l'absence d'une modalité.",
        "- **Hors-périmètre** : prédiction parcellaire infra-nationale, autres cultures que le blé, décision agronomique "
        "ou financière automatisée sans validation terrain.",
        "",
        "## 3. Données et prétraitement",
        "",
        f"- **Entrées image (7)** : `{', '.join(get(cfg, 'fusion.image_features'))}`.",
        f"- **Entrées tabulaires (4)** : `{', '.join(get(cfg, 'fusion.tabular_features'))}`.",
        f"- **Cible** : `{get(cfg, 'fusion.target')}` (`hg/ha`).",
        f"- **Découpage temporel strict** : train `{get(cfg, 'split.train_years')}`, "
        f"validation `{get(cfg, 'split.val_years')}`, test verrouillé `{get(cfg, 'split.test_years')}`.",
        "",
        "## 4. Critères de sélection et comparaison multicritère",
        "",
        "Pondération (calculée uniquement sur validation) : 55 % MAE validation + 35 % robustesse aux modalités manquantes sur validation + 5 % latence p95 (budget 10 ms) + 5 % complexité (budget 10k params). Les métriques test ci-dessous sont rapportées uniquement post-sélection.",
        "",
        "| Modèle | MAE val (hg/ha) | Robustesse val manquante | MAE test (post-sélection) | RMSE test | R² test | Latence p50 / p95 (ms) | Params | Score coût (val) |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for v, c in cand.items():
        r2_str = f"{c['r2_mean']:.3f}" if c["r2_mean"] is not None else "n/a"
        lines.append(
            f"| `{v}` | {c['val_mae_mean']:.1f} ± {c['val_mae_std']:.1f} | {c['val_missingness_mean_mae']:.1f} | "
            f"{c['mae_mean']:.1f} ± {c['mae_std']:.1f} | {c['rmse_mean']:.1f} | {r2_str} | "
            f"{c['latency_cpu_batch1_p50_ms']:.3f} / {c['latency_cpu_batch1_p95_ms']:.3f} | "
            f"{c['n_params']} | {c['composite_cost_score']:.3f} |"
        )

    lines += [
        "",
        "## 5. Compression et latence (Bonus)",
        "",
        "| Variante | MAE test | ΔMAE vs FP32 | Latence p50 / p95 (ms) | Taille state_dict (Ko) |",
        "|---|---:|---:|---|---:|",
        f"| FP32 référence | {comp['fp32_baseline']['mae']:.1f} | +0.0 | "
        f"{comp['fp32_baseline']['latency_batch1']['p50_ms']:.3f} / {comp['fp32_baseline']['latency_batch1']['p95_ms']:.3f} | "
        f"{comp['fp32_baseline']['state_dict_bytes'] / 1024:.1f} |",
        f"| Quantification dynamique INT8 | {comp['dynamic_int8_quantization']['mae']:.1f} | "
        f"{comp['dynamic_int8_quantization']['mae_delta_vs_fp32']:+.1f} | "
        f"{comp['dynamic_int8_quantization']['latency_batch1']['p50_ms']:.3f} / {comp['dynamic_int8_quantization']['latency_batch1']['p95_ms']:.3f} | "
        f"{comp['dynamic_int8_quantization']['state_dict_bytes'] / 1024:.1f} |",
        f"| Élagage L1 30 % | {comp['l1_pruning_30pct']['mae']:.1f} | "
        f"{comp['l1_pruning_30pct']['mae_delta_vs_fp32']:+.1f} | "
        f"{comp['l1_pruning_30pct']['latency_batch1']['p50_ms']:.3f} / {comp['l1_pruning_30pct']['latency_batch1']['p95_ms']:.3f} | "
        f"(sparsité {100 * comp['l1_pruning_30pct']['achieved_sparsity']:.1f}%) |",
    ]

    if err:
        lines += [
            "",
            "## 6. Performances par sous-groupe (Analyse d'erreurs)",
            "",
        ]
        for label, s in err["subgroups"]["by_macro_region"].items():
            lines.append(
                f"- **{label}** (n={s['n']}) : MAE `selected_fusion` = **{s['mae_selected']:.1f}** "
                f"(vs `tabular_only` = {s['mae_tabular_only']:.1f}, `image_only` = {s['mae_image_only']:.1f})."
            )

    if robustness:
        lines += [
            "",
            "## 7. Robustesse observée",
            "",
            f"- Absence totale d'image (100 %) : MAE = **{robustness['missing_modalities']['image']['100%'][chosen]['mae_mean']:.1f}** "
            f"(vs `simple_fusion` = {robustness['missing_modalities']['image']['100%']['simple_fusion']['mae_mean']:.1f}).",
            f"- Absence totale de tabulaire (100 %) : MAE = **{robustness['missing_modalities']['tabular']['100%'][chosen]['mae_mean']:.1f}**.",
        ]
        mismatch_row = robustness["modality_mismatch"]["100%"].get(chosen)
        if mismatch_row:
            lines.append(
                f"- Incohérence 100 % des paires : le modèle suit la modalité tabulaire dans "
                f"**{mismatch_row['follows_tabular_pct']:.1f} %** des cas."
            )

    if xai:
        ms = xai["modality_shapley"]
        em = xai["emap_interactions"]
        lines += [
            "",
            "## 8. Explicabilité (XAI)",
            "",
            f"- Contributions Shapley moyennes : **Image {ms['share_image_pct']:.1f} %**, **Tabulaire {ms['share_tabular_pct']:.1f} %**.",
            f"- Projection EMAP : **{100 * em['additive_variance_share']:.1f} %** de variance additive, "
            f"**{100 * em['interaction_variance_share']:.1f} %** d'interactions croisées.",
        ]

    if partie_e and partie_e.get("significance"):
        sig = partie_e["significance"].get(chosen)
        if sig:
            lines += [
                "",
                "## 9. Significativité statistique (Partie A)",
                "",
                f"- `{chosen}` vs `{partie_e['best_unimodal']}` : Wilcoxon p Holm = **{sig['p_value']:.4f}** "
                f"(n={sig['n_pairs']} observations).",
            ]

    lines += [
        "",
        "## 10. Limites, risques et biais",
        "",
        "- **Décalage d'échelle spatiale** : le rendement cible est national tandis que l'emprise image couvre ±0,06° (~12×12 km).",
        "- **Taille d'échantillon** : 160 observations au total (100 train, 20 val, 40 test) ; variance inter-graine sensible.",
        "- **Sensibilité climatique / tabulaire** : la modalité tabulaire porte la majorité du signal prédictif ; "
        "une corruption sévère des données météo dégrade fortement les prédictions.",
        "- **Absence de masque cultural fin** : les statistiques NDVI incluent toute végétation dans l'emprise régionale.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--smoke-test-only", action="store_true")
    args = ap.parse_args(argv)
    payload = select_final_model(load_config(args.config), smoke_test_only=args.smoke_test_only)
    print(json.dumps({
        "selected_variant": payload["selected_variant"],
        "selected_seed": payload["selected_seed"],
        "registered_model": payload["mlflow_registry"]["registered_model_name"],
        "model_uri": payload["mlflow_registry"]["model_uri"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
