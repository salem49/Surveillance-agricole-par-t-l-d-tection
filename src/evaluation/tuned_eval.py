"""Réévaluation isolée des 4 variantes avec leurs meilleures configs HPO (Partie B).

Réentraîne et évalue sur 5 graines (42..46) chaque variante avec ses hyperparamètres
figés d'après validation (`reports/optimization_summary.json`), écrit tous les
livrables dans `reports/tuned_eval/` sans modifier les résultats existants dans
`reports/`, puis produit l'agrégation statistique (IC95% et Wilcoxon Holm).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import shutil
from pathlib import Path

import torch

from src.ablation import _set
from src.config import get, load_config, path_of
from src.errors import QualityGateError
from src.evaluation.aggregate import main as aggregate_main
from src.evaluation.engine import evaluate
from src.evaluation.error_analysis import analyze_errors
from src.evaluation.explainability import run_explainability
from src.evaluation.robustness import run_robustness
from src.evaluation.select_model import select_final_model
from src.training.data import MultimodalCSVDataset, Standardizer
from src.training.engine import VARIANTS, _fit_variant, _guard, _seed, _sha

TUNED_SEEDS = [42, 43, 44, 45, 46]


def _load_frozen_hpo_configs(reports_root: Path) -> tuple[dict[str, dict], dict]:
    """Charge les meilleures configs par variante en vérifiant qu'aucun test n'a servi au choix."""
    opt_path = reports_root / "optimization_summary.json"
    if not opt_path.is_file():
        raise QualityGateError(f"Résumé Optuna introuvable : {opt_path}")
    opt = json.loads(opt_path.read_text(encoding="utf-8"))
    if opt.get("validation_only") is not True or opt.get("test_set_used") is not False:
        raise QualityGateError("Les hyperparamètres HPO doivent être validés uniquement sur validation")
    per_variant = opt.get("per_variant", {})
    budget = opt.get("budget", {})
    max_epochs = int(budget["max_epochs"])
    patience = int(budget["early_stopping_patience"])
    configs: dict[str, dict] = {}
    for variant in VARIANTS:
        if variant not in per_variant or "best_params" not in per_variant[variant]:
            raise QualityGateError(f"Meilleure config HPO absente pour {variant}")
        params = dict(per_variant[variant]["best_params"])
        params["training.epochs"] = max_epochs
        params["training.early_stopping_patience"] = patience
        configs[variant] = params
    return configs, opt


def run_tuned_evaluation(
    cfg: dict,
    out_dir: Path | None = None,
    seeds: list[int] | None = None,
) -> dict:
    """Entraîne les 4 variantes avec leurs configs HPO figées et évalue dans `out_dir`."""
    _guard(cfg, smoke_test_only=False)
    base_reports = path_of(cfg, "paths.reports")
    target_dir = (out_dir or (base_reports / "tuned_eval")).resolve()
    eval_seeds = list(seeds or TUNED_SEEDS)

    frozen_configs, opt = _load_frozen_hpo_configs(base_reports)
    processed = path_of(cfg, "paths.processed")
    image_features = get(cfg, "fusion.image_features")
    tabular_features = get(cfg, "fusion.tabular_features")
    target = get(cfg, "fusion.target")

    train_data = MultimodalCSVDataset(processed / "train.csv", image_features, tabular_features, target)
    val_data = MultimodalCSVDataset(processed / "val.csv", image_features, tabular_features, target)
    if len(train_data) < 2 or len(val_data) < 1:
        raise QualityGateError("Train exige au moins deux observations et validation au moins une")

    image_scaler = Standardizer().fit(train_data.image[train_data.masks[:, 0] == 1])
    tab_scaler = Standardizer().fit(train_data.tabular[train_data.masks[:, 1] == 1])
    y_mean = float(train_data.targets.mean())
    y_scale = float(train_data.targets.std()) or 1.0

    device = get(cfg, "training.device")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    models_dir = target_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in eval_seeds:
        seed_dir = models_dir / f"seed_{seed}"
        for variant in VARIANTS:
            variant_cfg = copy.deepcopy(cfg)
            _set(variant_cfg, "paths.reports", str(target_dir))
            _set(variant_cfg, "training.seeds", eval_seeds)
            for dotted, value in frozen_configs[variant].items():
                _set(variant_cfg, dotted, value)
            _seed(seed)
            results.append(
                _fit_variant(
                    variant, seed, train_data, val_data, variant_cfg,
                    image_scaler, tab_scaler, y_mean, y_scale, seed_dir, device,
                )
            )

    training_payload = {
        "synthetic_test_only": False,
        "scientific_evaluation": True,
        "validation_only_hpo": True,
        "test_set_used_for_selection": False,
        "seeds": eval_seeds,
        "device": device,
        "hpo_source": str(base_reports / "optimization_summary.json"),
        "frozen_configs": frozen_configs,
        "variants": results,
        "train_sha256": _sha(processed / "train.csv"),
        "val_sha256": _sha(processed / "val.csv"),
        "opt_budget": opt.get("budget", {}),
    }
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "training_summary.json").write_text(
        json.dumps(training_payload, indent=2), encoding="utf-8"
    )
    with (target_dir / "training_curves.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["seed", "variant", "epoch", "train_mse_normalized", "val_mae_target_units"])
        for item in results:
            hist = torch.load(item["checkpoint"], map_location="cpu", weights_only=False)["history"]
            for row in hist:
                writer.writerow([
                    item["seed"], item["variant"], row["epoch"],
                    row["train_mse_normalized"], row["val_mae_target_units"],
                ])

    intermodal_src = base_reports / "stage_stats" / "intermodal.json"
    intermodal_dst = target_dir / "stage_stats" / "intermodal.json"
    intermodal_dst.parent.mkdir(parents=True, exist_ok=True)
    if intermodal_src.resolve() != intermodal_dst.resolve():
        shutil.copyfile(intermodal_src, intermodal_dst)

    eval_cfg = copy.deepcopy(cfg)
    _set(eval_cfg, "paths.reports", str(target_dir))
    _set(eval_cfg, "training.seeds", eval_seeds)
    _set(eval_cfg, "training.tracking_experiment", "rendement-agricole-task5-tuned-eval")
    eval_summary = evaluate(eval_cfg, smoke_test_only=False)

    # Normalise la référence interne dans evaluation_summary.json vers le dossier cible
    summary_path = target_dir / "evaluation_summary.json"
    eval_summary["predictions_file"] = str((target_dir / "predictions_individual.csv").as_posix())
    summary_path.write_text(json.dumps(eval_summary, indent=2, allow_nan=False), encoding="utf-8")

    aggregate_main([
        "--summary", str(summary_path),
        "--out-json", str(target_dir / "partie_e_summary.json"),
        "--out-md", str(target_dir / "partie_e_table.md"),
    ])
    return {"out_dir": str(target_dir), "seeds": eval_seeds, "variants": VARIANTS}


def run_tuned_downstream(
    cfg: dict,
    out_dir: Path | None = None,
    seeds: list[int] | None = None,
) -> dict:
    """Exécute les 4 analyses aval (erreurs, robustesse, XAI, sélection) dans `out_dir`."""
    _guard(cfg, smoke_test_only=False)
    base_reports = path_of(cfg, "paths.reports")
    target_dir = (out_dir or (base_reports / "tuned_eval")).resolve()
    summary_path = target_dir / "evaluation_summary.json"
    if not summary_path.is_file():
        raise QualityGateError(f"Résumé tuné introuvable : {summary_path}")

    train_summary_path = target_dir / "training_summary.json"
    if seeds is not None:
        eval_seeds = list(seeds)
    elif train_summary_path.is_file():
        eval_seeds = [int(s) for s in json.loads(train_summary_path.read_text(encoding="utf-8"))["seeds"]]
    else:
        eval_seeds = list(TUNED_SEEDS)

    intermodal_src = base_reports / "stage_stats" / "intermodal.json"
    intermodal_dst = target_dir / "stage_stats" / "intermodal.json"
    intermodal_dst.parent.mkdir(parents=True, exist_ok=True)
    if intermodal_src.is_file() and intermodal_src.resolve() != intermodal_dst.resolve():
        shutil.copyfile(intermodal_src, intermodal_dst)

    down_cfg = copy.deepcopy(cfg)
    _set(down_cfg, "project.name", f"{get(cfg, 'project.name')}-tuned")
    _set(down_cfg, "paths.reports", str(target_dir))
    _set(down_cfg, "training.seeds", eval_seeds)
    _set(down_cfg, "training.tracking_experiment", "rendement-agricole-task5-tuned-eval")

    err = analyze_errors(down_cfg, summary_path=summary_path, smoke_test_only=False)
    rob = run_robustness(down_cfg, smoke_test_only=False)
    xai = run_explainability(down_cfg, smoke_test_only=False)
    sel = select_final_model(down_cfg, smoke_test_only=False)
    return {
        "out_dir": str(target_dir),
        "seeds": eval_seeds,
        "error_analysis_mae": err["overall"]["mae_mean"],
        "robustness_missing_img_100": rob["missing_modalities"]["image"]["100%"][sel["selected_variant"]]["mae_mean"],
        "xai_share_image_pct": xai["modality_shapley"]["share_image_pct"],
        "selected_variant": sel["selected_variant"],
        "selected_seed": sel["selected_seed"],
        "registered_model_name": sel["mlflow_registry"]["registered_model_name"],
        "model_uri": sel["mlflow_registry"]["model_uri"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--out-dir", default="reports/tuned_eval")
    ap.add_argument("--mode", default="all", choices=("train-eval", "downstream", "all"))
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    target = Path(args.out_dir)
    out: dict = {}
    if args.mode in ("train-eval", "all"):
        out["train_eval"] = run_tuned_evaluation(cfg, out_dir=target)
    if args.mode in ("downstream", "all"):
        out["downstream"] = run_tuned_downstream(cfg, out_dir=target)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
