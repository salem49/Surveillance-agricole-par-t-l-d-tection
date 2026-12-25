"""Locked-test evaluation for independently trained Task 4 variants."""

from __future__ import annotations

import json
import hashlib
import csv
from pathlib import Path
import subprocess

import numpy as np
import torch

from src.config import get, path_of
from src.errors import QualityGateError
from src.fusion.metrics import mae, r2, rmse
from src.training.data import MultimodalCSVDataset
from src.training.engine import VARIANTS, _guard, _seed
from src.training.models import build_model


def summarize_seeds(values: list[float]) -> dict[str, float | None]:
    """Descriptive seed summary; an undefined metric remains null."""
    return {
        "mean": float(np.mean(values)) if values else None,
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
    }


def evaluate(cfg, smoke_test_only=False):
    _guard(cfg, smoke_test_only)
    seeds = get(cfg, "training.seeds")
    _seed(seeds[0])
    processed, reports = path_of(cfg, "paths.processed"), path_of(cfg, "paths.reports")
    test = MultimodalCSVDataset(processed / "test.csv", get(cfg, "fusion.image_features"),
                                get(cfg, "fusion.tabular_features"), get(cfg, "fusion.target"))
    device = get(cfg, "training.device")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    lock = Path("dvc.lock")
    sample_ids = [f"{key['Area']}|{key['Item']}|{key['Year']}" if any(key.values()) else f"row_{index:06d}"
                  for index, key in enumerate(test.keys)]
    if len(set(sample_ids)) != len(sample_ids):
        raise QualityGateError("Identifiants d'observation dupliqués dans le test verrouillé")
    regions = [key["Area"] for key in test.keys]
    years = [key["Year"] for key in test.keys]
    result = {"synthetic_test_only": bool(smoke_test_only), "scientific_evaluation": not smoke_test_only,
              "n_test": len(test), "unit": "yield_hg_ha", "test_sha256": sha(processed / "test.csv"),
              "git_commit": commit, "dvc_lock_sha256": sha(lock) if lock.exists() else None,
              "seeds": seeds, "sample_ids": sample_ids, "models": {}, "predictions": {},
              "aggregate_across_seeds": {}, "predictions_file": "reports/predictions_individual.csv"}
    x_img, x_tab, target = test.image, test.tabular, test.targets
    masks = {
        "both": test.masks.copy(),
        "image_missing": np.tile([0.0, 1.0], (len(test), 1)).astype(np.float32),
        "tabular_missing": np.tile([1.0, 0.0], (len(test), 1)).astype(np.float32),
    }
    for name in VARIANTS:
        result["models"][name] = {}
        result["predictions"][name] = {}
        seed_metrics = {scenario: {metric: [] for metric in ("MAE", "RMSE", "R2")}
                        for scenario in (masks if name == "selected_fusion" else {"both": None})}
        for seed in seeds:
            checkpoint_path = reports / "models" / f"seed_{seed}" / f"{name}.pt"
            if not checkpoint_path.is_file():
                raise QualityGateError(f"Modèle entraîné absent : {checkpoint_path}")
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            model = build_model(name, ckpt["n_image"], ckpt["n_tabular"], ckpt["hidden"], ckpt["latent"], ckpt["dropout"])
            model.load_state_dict(ckpt["state_dict"])
            model.to(device).eval()
            img = torch.from_numpy(((x_img - ckpt["image_mean"]) / ckpt["image_scale"]).astype(np.float32)).to(device)
            tab = torch.from_numpy(((x_tab - ckpt["tabular_mean"]) / ckpt["tabular_scale"]).astype(np.float32)).to(device)
            scenarios = masks if name == "selected_fusion" else {"both": masks["both"]}
            result["models"][name][str(seed)] = {}
            result["predictions"][name][str(seed)] = {}
            for scenario, scenario_mask in scenarios.items():
                mask = scenario_mask * test.masks
                with torch.no_grad():
                    prediction = model(img, tab, torch.from_numpy(mask).to(device)).cpu().numpy()
                prediction = prediction * ckpt["target_scale"] + ckpt["target_mean"]
                values = {"MAE": mae(target, prediction), "RMSE": rmse(target, prediction), "R2": r2(target, prediction)}
                result["models"][name][str(seed)][scenario] = values
                result["predictions"][name][str(seed)][scenario] = {
                    "sample_id": sample_ids,
                    "region": regions,
                    "year": years,
                    "target": target.astype(float).tolist(),
                    "prediction": prediction.astype(float).tolist(),
                }
                for metric, value in values.items():
                    if value is not None:
                        seed_metrics[scenario][metric].append(value)
        result["aggregate_across_seeds"][name] = {
            scenario: {f"{metric}_{stat}": value
                       for metric, values in metrics.items()
                       for stat, value in summarize_seeds(values).items()}
            for scenario, metrics in seed_metrics.items()
        }
    reports.mkdir(parents=True, exist_ok=True)
    predictions_path = reports / "predictions_individual.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["model", "seed", "scenario", "row", "target", "prediction", "absolute_error",
                        "sample_id", "region", "year"],
        )
        writer.writeheader()
        for model_name, seed_results in result["predictions"].items():
            for seed, scenarios in seed_results.items():
                for scenario, values in scenarios.items():
                    for row_index, (actual, predicted, sample_id, region, year) in enumerate(
                        zip(values["target"], values["prediction"], values["sample_id"],
                            values["region"], values["year"])
                    ):
                        writer.writerow({
                            "model": model_name,
                            "seed": seed,
                            "scenario": scenario,
                            "row": row_index,
                            "target": actual,
                            "prediction": predicted,
                            "absolute_error": abs(actual - predicted),
                            "sample_id": sample_id,
                            "region": region,
                            "year": year,
                        })
    (reports / "evaluation_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    dvc_metrics = {
        f"{model}.{scenario}.{metric}": value
        for model, scenarios in result["aggregate_across_seeds"].items()
        for scenario, metrics in scenarios.items()
        for metric, value in metrics.items()
        if value is not None and np.isfinite(value)
    }
    (reports / "metrics.json").write_text(json.dumps(dvc_metrics, indent=2, allow_nan=False), encoding="utf-8")
    try:
        import mlflow
        mlflow.set_tracking_uri(get(cfg, "training.tracking_uri"))
        mlflow.set_experiment(get(cfg, "training.tracking_experiment"))
        with mlflow.start_run(run_name="smoke-synthetic-evaluation" if smoke_test_only else "task4-evaluation"):
            mlflow.set_tags({"synthetic_test_only": str(bool(smoke_test_only)).lower(),
                             "scientific_evaluation": str(not smoke_test_only).lower(), "data_split": "locked_test",
                             "git_commit": commit or "unknown"})
            if not smoke_test_only:
                for model_name, seed_results in result["models"].items():
                    for seed, scenarios in seed_results.items():
                        for scenario, metrics in scenarios.items():
                            mlflow.log_metrics({f"{model_name}.{scenario}.{k}": v for k, v in metrics.items() if v is not None}, step=int(seed))
                for model_name, scenarios in result["aggregate_across_seeds"].items():
                    for scenario, metrics in scenarios.items():
                        mlflow.log_metrics({f"{model_name}.{scenario}.{k}": v for k, v in metrics.items() if v is not None})
            mlflow.log_artifact(str(reports / "evaluation_summary.json"), artifact_path="evaluation")
            mlflow.log_artifact(str(reports / "metrics.json"), artifact_path="evaluation")
    except ImportError as exc:
        raise QualityGateError("MLflow requis pour le suivi d'évaluation") from exc
    return result
