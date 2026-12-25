"""Optimisation TPE + pruning à budget comparable pour les 4 variantes.

Chaque variante dispose du même budget (essais, délai, époques, pruning, espace de
6 hyperparamètres) et d'un objectif calculé uniquement sur validation : train.csv
sert à ajuster les normalisations, val.csv au choix des hyperparamètres et aux
contrôles de robustesse. Le jeu de test verrouillé n'est jamais lu ici.

`selected_fusion` reste le candidat de référence ; la promotion en modèle final et
l'évaluation sur test se font ensuite par les étapes dédiées (`make train`,
`make evaluate`, `make aggregate`).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import optuna
import torch

from src.config import get, load_config, path_of
from src.errors import QualityGateError
from src.training.data import MultimodalCSVDataset, Standardizer
from src.training.engine import _fit_variant, _guard, _seed, _sha, val_scenario_maes
from src.training.models import build_model

REFERENCE_VARIANT = "selected_fusion"
ARCH_PARAM_BY_VARIANT = {
    "image_only": ("fusion.hidden", "hidden"),
    "tabular_only": ("fusion.hidden", "hidden"),
    "simple_fusion": ("fusion.hidden", "hidden"),
    "selected_fusion": ("model.latent_dim", "latent_dim"),
}
SHARED_PARAM_KEYS = ("dropout", "learning_rate", "weight_decay", "batch_size", "modality_dropout")
TRIAL_PARAMS = (
    "fusion.hidden", "model.latent_dim", "model.dropout", "training.learning_rate",
    "training.weight_decay", "training.batch_size", "training.modality_dropout",
)
TRIAL_COLUMNS = ("variant", "trial", "state", "val_mae_target_units", "epochs", "seconds", *TRIAL_PARAMS)


def _variant_params(variant: str) -> tuple[str, str]:
    if variant not in ARCH_PARAM_BY_VARIANT:
        raise QualityGateError(f"Variante non prise en charge pour l'optimisation : {variant}")
    return ARCH_PARAM_BY_VARIANT[variant]


def _set(cfg: dict, dotted: str, value) -> None:
    node = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value


def _suggest_params(trial: optuna.Trial, space: dict, variant: str) -> dict[str, object]:
    """6 hyperparamètres par variante : 1 architecture + 5 entraînement."""
    arch_dotted, arch_key = _variant_params(variant)
    return {
        arch_dotted: trial.suggest_categorical(arch_key, space[arch_key]),
        "model.dropout": trial.suggest_categorical("dropout", space["dropout"]),
        "training.learning_rate": trial.suggest_float(
            "learning_rate", min(space["learning_rate"]), max(space["learning_rate"]), log=True
        ),
        "training.weight_decay": trial.suggest_float(
            "weight_decay", min(space["weight_decay"]), max(space["weight_decay"]), log=True
        ),
        "training.batch_size": trial.suggest_categorical("batch_size", space["batch_size"]),
        "training.modality_dropout": trial.suggest_categorical(
            "modality_dropout", space["modality_dropout"]
        ),
    }


def _trial_cfg(cfg: dict, params: dict, epochs: int, patience: int) -> dict:
    trial_cfg = copy.deepcopy(cfg)
    for dotted, value in params.items():
        _set(trial_cfg, dotted, value)
    _set(trial_cfg, "training.epochs", epochs)
    _set(trial_cfg, "training.early_stopping_patience", patience)
    return trial_cfg


def _baseline_params(cfg: dict, variant: str) -> dict[str, object]:
    arch_dotted, _ = _variant_params(variant)
    return {
        arch_dotted: get(cfg, "fusion.hidden" if arch_dotted == "fusion.hidden" else "model.latent_dim"),
        "model.dropout": get(cfg, "model.dropout"),
        "training.learning_rate": get(cfg, "training.learning_rate"),
        "training.weight_decay": get(cfg, "training.weight_decay"),
        "training.batch_size": get(cfg, "training.batch_size"),
        "training.modality_dropout": get(cfg, "training.modality_dropout"),
    }


def _load_val_only_data(cfg: dict):
    processed = path_of(cfg, "paths.processed")
    image_features = get(cfg, "fusion.image_features")
    tabular_features = get(cfg, "fusion.tabular_features")
    target = get(cfg, "fusion.target")
    train_data = MultimodalCSVDataset(processed / "train.csv", image_features, tabular_features, target)
    val_data = MultimodalCSVDataset(processed / "val.csv", image_features, tabular_features, target)
    if len(train_data) < 2 or len(val_data) < 1:
        raise QualityGateError("Optimisation exige au moins deux lignes train et une ligne validation")
    image_scaler = Standardizer().fit(train_data.image[train_data.masks[:, 0] == 1])
    tab_scaler = Standardizer().fit(train_data.tabular[train_data.masks[:, 1] == 1])
    y_mean = float(train_data.targets.mean())
    y_scale = float(train_data.targets.std()) or 1.0
    device = get(cfg, "training.device")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise QualityGateError("CUDA configuré mais indisponible")
    return train_data, val_data, image_scaler, tab_scaler, y_mean, y_scale, device


def _fit_one(cfg: dict, variant: str, params: dict, epochs: int, patience: int, seed: int,
             data, output: Path, on_epoch=None) -> dict:
    train_data, val_data, image_scaler, tab_scaler, y_mean, y_scale, device = data
    trial_cfg = _trial_cfg(cfg, params, epochs, patience)
    _seed(seed)
    return _fit_variant(
        variant, seed, train_data, val_data, trial_cfg,
        image_scaler, tab_scaler, y_mean, y_scale, output, device, on_epoch=on_epoch,
    )


def _scenario_maes_for_params(cfg: dict, variant: str, params: dict, epochs: int, patience: int,
                              seed: int, data, output: Path) -> dict:
    train_data, val_data, image_scaler, tab_scaler, y_mean, y_scale, device = data
    fitted = _fit_one(cfg, variant, params, epochs, patience, seed, data, output)
    ckpt = torch.load(fitted["checkpoint"], map_location="cpu", weights_only=False)
    model = build_model(
        variant, ckpt["n_image"], ckpt["n_tabular"],
        ckpt["hidden"], ckpt["latent"], ckpt["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    return {
        "best_val_mae_target_units": fitted["best_val_mae_target_units"],
        "scenarios": val_scenario_maes(
            model, val_data, image_scaler, tab_scaler, y_mean, y_scale, device
        ),
        "epochs": fitted["epochs"],
    }


def _robustness(cfg: dict, variant: str, best_params: dict, data) -> dict:
    seeds = get(cfg, "optimization.robustness_seeds")
    out = path_of(cfg, "paths.reports") / "optimization_trials"
    baselines = {
        "baseline": (_baseline_params(cfg, variant), get(cfg, "training.epochs"),
                     get(cfg, "training.early_stopping_patience")),
        "tuned": (best_params, get(cfg, "optimization.max_epochs"),
                  get(cfg, "optimization.early_stopping_patience")),
    }
    results: dict[str, dict[str, list[float]]] = {}
    for label, (params, epochs, patience) in baselines.items():
        per_scenario: dict[str, list[float]] = {}
        for seed in seeds:
            run = _scenario_maes_for_params(
                cfg, variant, params, epochs, patience, seed, data,
                out / f"robustness_{variant}_{label}_seed_{seed}",
            )
            for scenario, value in {"both": run["best_val_mae_target_units"], **run["scenarios"]}.items():
                per_scenario.setdefault(scenario, []).append(float(value))
        results[label] = per_scenario
    summary = {
        label: {
            scenario: {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            }
            for scenario, values in per_scenario.items()
        }
        for label, per_scenario in results.items()
    }
    improved = summary["tuned"]["both"]["mean"] <= summary["baseline"]["both"]["mean"]
    no_regression = all(
        summary["tuned"][scenario]["mean"] <= summary["baseline"][scenario]["mean"] * 1.10
        for scenario in ("image_missing", "tabular_missing")
    )
    return {
        "variant": variant,
        "seeds": seeds,
        "validation_only": True,
        "by_variant": summary,
        "tuned_accepted_on_validation": bool(improved and no_regression),
        "final_model_selected": False,
        "promotion_status": "candidate_only",
    }


def _best_params_from_trial(trial: optuna.Trial | None, variant: str) -> dict[str, object]:
    if trial is None:
        return {}
    arch_dotted, arch_key = _variant_params(variant)
    keys = [arch_dotted, "model.dropout", "training.learning_rate", "training.weight_decay",
            "training.batch_size", "training.modality_dropout"]
    short = {"model.dropout": "dropout", "training.learning_rate": "learning_rate",
             "training.weight_decay": "weight_decay", "training.batch_size": "batch_size",
             "training.modality_dropout": "modality_dropout", arch_dotted: arch_key}
    return {dotted: trial.params[short[dotted]] for dotted in keys if short[dotted] in trial.params}


def _run_study(cfg: dict, variant: str, data, opt_seed: int):
    opt_cfg = get(cfg, "optimization")
    sampler = optuna.samplers.TPESampler(seed=opt_seed)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=int(opt_cfg["prune_startup_trials"]),
        n_warmup_steps=int(opt_cfg["prune_warmup_epochs"]),
        interval_steps=int(opt_cfg["prune_interval"]),
    )
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    trials_log: list[dict] = []
    trials_dir = path_of(cfg, "paths.reports") / "optimization_trials" / variant

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, opt_cfg["search_space"], variant)
        seed = opt_seed + trial.number
        start = time.perf_counter()
        value = None
        epochs = 0
        status = "PRUNED"

        def on_epoch(epoch: int, val_mae: float | None) -> None:
            if val_mae is not None and np.isfinite(val_mae):
                trial.report(float(val_mae), epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        try:
            fitted = _fit_one(
                cfg, variant, params, int(opt_cfg["max_epochs"]),
                int(opt_cfg["early_stopping_patience"]), seed, data,
                trials_dir / f"trial_{trial.number}", on_epoch=on_epoch,
            )
            value = float(fitted["best_val_mae_target_units"])
            epochs = int(fitted["epochs"])
            status = "COMPLETE"
            return value
        finally:
            record = {
                "variant": variant,
                "trial": trial.number,
                "state": status,
                "val_mae_target_units": value,
                "epochs": epochs,
                "seconds": time.perf_counter() - start,
                **params,
            }
            trials_log.append(record)
            import mlflow

            with mlflow.start_run(run_name=f"{variant}_trial_{trial.number}", nested=True):
                mlflow.set_tags({
                    "variant": variant,
                    "optuna_trial_state": status,
                    "validation_only": "true",
                    "test_set_used": "false",
                })
                for dotted in TRIAL_PARAMS:
                    if dotted in params:
                        mlflow.log_param(dotted, params[dotted])
                if value is not None:
                    mlflow.log_metric("val_mae_target_units", value)
                mlflow.log_metrics({"trial_epochs": epochs, "trial_seconds": record["seconds"]})

    study.optimize(objective, n_trials=int(opt_cfg["n_trials"]),
                   timeout=int(opt_cfg["timeout_seconds"]))
    return study, trials_log


def optimize(cfg, smoke_test_only: bool = False) -> dict:
    _guard(cfg, smoke_test_only)
    opt_cfg = get(cfg, "optimization")
    variants = list(opt_cfg["variants"])
    data = _load_val_only_data(cfg)
    reports = path_of(cfg, "paths.reports")
    reports.mkdir(parents=True, exist_ok=True)
    opt_seed = int(opt_cfg["seed"])
    started = time.perf_counter()
    all_trials: list[dict] = []
    per_variant: dict[str, dict] = {}

    import mlflow

    mlflow.set_tracking_uri(get(cfg, "training.tracking_uri"))
    mlflow.set_experiment(get(cfg, "training.tracking_experiment"))
    run_name = "smoke-hpo-comparable-budget" if smoke_test_only else "task4-hpo-comparable-budget"
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags({
            "stage": "hyperparameter_optimization",
            "synthetic_test_only": str(bool(smoke_test_only)).lower(),
            "scientific_evaluation": str(not smoke_test_only).lower(),
            "validation_only": "true",
            "test_set_used": "false",
            "comparable_budget": "true",
            "reference_candidate": REFERENCE_VARIANT,
            "final_model_selected": "false",
            "sampler": "tpe",
            "pruner": "median",
        })
        mlflow.log_params({
            "variants": ",".join(variants),
            "n_trials_per_variant": int(opt_cfg["n_trials"]),
            "timeout_seconds_per_variant": int(opt_cfg["timeout_seconds"]),
            "max_epochs": int(opt_cfg["max_epochs"]),
            "early_stopping_patience": int(opt_cfg["early_stopping_patience"]),
            "optuna_seed": opt_seed,
            "tpe_startup_trials": int(opt_cfg["prune_startup_trials"]),
        })
        for variant in variants:
            study, trials_log = _run_study(cfg, variant, data, opt_seed)
            all_trials.extend(trials_log)
            completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            best_trial = study.best_trial if completed else None
            best_params = _best_params_from_trial(best_trial, variant)
            robustness = _robustness(cfg, variant, best_params, data) if best_params else {}
            per_variant[variant] = {
                "n_trials": len(study.trials),
                "n_complete": int(len(completed)),
                "n_pruned": int(sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)),
                "best_val_mae_target_units": float(study.best_value) if completed else None,
                "best_params": best_params,
                "robustness": robustness,
            }
            mlflow.log_metric(f"{variant}.best_val_mae_target_units",
                              float(study.best_value) if completed else 0.0)
            mlflow.log_metric(f"{variant}.n_pruned",
                              sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials))
            for dotted, value in best_params.items():
                mlflow.log_param(f"{variant}.best_{dotted}", value)

        with (reports / "optimization_trials.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=TRIAL_COLUMNS)
            writer.writeheader()
            writer.writerows(all_trials)
        mlflow.log_artifact(str(reports / "optimization_trials.csv"), artifact_path="optimization")

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    reference = per_variant.get(REFERENCE_VARIANT, {})
    payload = {
        "synthetic_test_only": bool(smoke_test_only),
        "scientific_evaluation": not smoke_test_only,
        "validation_only": True,
        "test_set_used": False,
        "comparable_budget": True,
        "variants": variants,
        "reference_candidate": REFERENCE_VARIANT,
        "final_model_selected": False,
        "promotion_status": "candidate_only",
        "sampler": "tpe",
        "pruner": "median",
        "budget": {
            "n_trials_per_variant": int(opt_cfg["n_trials"]),
            "timeout_seconds_per_variant": int(opt_cfg["timeout_seconds"]),
            "max_epochs": int(opt_cfg["max_epochs"]),
            "early_stopping_patience": int(opt_cfg["early_stopping_patience"]),
            "prune_startup_trials": int(opt_cfg["prune_startup_trials"]),
            "prune_warmup_epochs": int(opt_cfg["prune_warmup_epochs"]),
            "prune_interval": int(opt_cfg["prune_interval"]),
            "hyperparameters_per_variant": 6,
            "search_space": opt_cfg["search_space"],
            "elapsed_seconds": time.perf_counter() - started,
        },
        "n_trials": int(opt_cfg["n_trials"]),
        "n_pruned": sum(item["n_pruned"] for item in per_variant.values()),
        "best_val_mae_target_units": reference.get("best_val_mae_target_units"),
        "best_params": reference.get("best_params", {}),
        "robustness": reference.get("robustness", {}),
        "per_variant": per_variant,
        "train_sha256": _sha(path_of(cfg, "paths.processed") / "train.csv"),
        "val_sha256": _sha(path_of(cfg, "paths.processed") / "val.csv"),
        "git_commit": commit,
    }
    (reports / "optimization_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--smoke-test-only", action="store_true",
                    help="Autorise uniquement le profil synthétique de tests")
    args = ap.parse_args(argv)
    payload = optimize(load_config(args.config), args.smoke_test_only)
    print(json.dumps({
        "variants": payload["variants"],
        "n_trials_per_variant": payload["budget"]["n_trials_per_variant"],
        "best_val_mae_by_variant": {
            name: item["best_val_mae_target_units"] for name, item in payload["per_variant"].items()
        },
        "n_pruned": payload["n_pruned"],
        "final_model_selected": payload["final_model_selected"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
