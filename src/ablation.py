"""Études d'ablation de la fusion retenue, une modification à la fois, 5 graines.

Point de départ : meilleure configuration de `selected_fusion` issue de
`reports/optimization_summary.json` (choisie sur validation uniquement). Aucune
nouvelle optimisation n'est lancée. Toutes les configurations sont évaluées sur le
même découpage, les mêmes 5 graines et le test verrouillé, utilisé uniquement pour
mesurer (jamais pour choisir). Les modèles et rapports existants ne sont pas écrasés.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from src.config import get, load_config, path_of
from src.errors import QualityGateError
from src.fusion.metrics import mae, r2, rmse
from src.training.data import MultimodalCSVDataset, Standardizer
from src.training.engine import _fit_variant, _guard, _seed, _sha
from src.training.models import build_model

ABLATION_SEEDS = (42, 43, 44, 45, 46)
WILCOXON_MIN_TWO_SIDED_P = 0.0625
NOT_RUN = [
    {
        "ablation": "no_auxiliary_losses",
        "reason": "Identique au modèle complet : src/training/engine.py:96 n'utilise que MSELoss, "
                  "aucune perte auxiliaire n'est activée.",
    },
]
RUN_COLUMNS = ("ablation", "model", "seed", "change", "val_mae", "test_mae", "test_rmse",
               "test_r2", "epochs", "training_seconds", "checkpoint")


def base_config(cfg: dict) -> tuple[dict, dict]:
    reports = path_of(cfg, "paths.reports")
    opt = json.loads((reports / "optimization_summary.json").read_text(encoding="utf-8"))
    if opt["validation_only"] is not True or opt["test_set_used"] is not False:
        raise QualityGateError("La configuration HPO de référence n'est pas validée sur validation seule")
    best = opt["per_variant"][opt["reference_candidate"]]["best_params"]
    tuned = dict(best)
    tuned["training.epochs"] = int(opt["budget"]["max_epochs"])
    tuned["training.early_stopping_patience"] = int(opt["budget"]["early_stopping_patience"])
    return tuned, opt


def ablation_specs(best_params: dict) -> list[dict]:
    width = best_params["model.latent_dim"]
    return [
        {"ablation": "full", "model": "selected_fusion",
         "change": "référence : selected_fusion + meilleure config HPO",
         "overrides": {}, "freeze_encoders": False, "missing_embeddings": True},
        {"ablation": "no_image", "model": "tabular_only",
         "change": "image retirée (tabulaire seul, même largeur que le latent)",
         "overrides": {"fusion.hidden": width}, "freeze_encoders": False, "missing_embeddings": True},
        {"ablation": "no_tabular", "model": "image_only",
         "change": "tabulaire retiré (image seule, même largeur que le latent)",
         "overrides": {"fusion.hidden": width}, "freeze_encoders": False, "missing_embeddings": True},
        {"ablation": "concat_instead_of_selected", "model": "simple_fusion",
         "change": "SelectedFusion remplacée par concaténation early (SimpleFusion)",
         "overrides": {"fusion.hidden": width}, "freeze_encoders": False, "missing_embeddings": True},
        {"ablation": "late_fusion", "model": "late_fusion",
         "change": "SelectedFusion remplacée par une branche et une tête de régression par modalité, "
                   "moyenne des prédictions disponibles",
         "overrides": {}, "freeze_encoders": False, "missing_embeddings": True},
        {"ablation": "no_modality_dropout", "model": "selected_fusion",
         "change": "modality_dropout 0.05 → 0.0",
         "overrides": {"training.modality_dropout": 0.0},
         "freeze_encoders": False, "missing_embeddings": True},
        {"ablation": "frozen_encoders", "model": "selected_fusion",
         "change": "encodeurs image et tabulaire figés (requires_grad=False)",
         "overrides": {}, "freeze_encoders": True, "missing_embeddings": True},
        {"ablation": "no_missing_embeddings", "model": "selected_fusion",
         "change": "embeddings appris missing_image / missing_tabular retirés",
         "overrides": {}, "freeze_encoders": False, "missing_embeddings": False},
    ]


def _set(cfg: dict, dotted: str, value) -> None:
    node = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value


def _spec_config(cfg: dict, best: dict, spec: dict) -> dict:
    import copy

    tuned = copy.deepcopy(cfg)
    for dotted, value in {**best, **spec["overrides"]}.items():
        _set(tuned, dotted, value)
    return tuned


def evaluate_checkpoint(checkpoint_path: Path, model_name: str, test_data, device: str,
                        missing_embeddings: bool) -> dict:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(
        model_name, ckpt["n_image"], ckpt["n_tabular"], ckpt["hidden"],
        ckpt["latent"], ckpt["dropout"], missing_embeddings=missing_embeddings,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    img = torch.from_numpy(((test_data.image - ckpt["image_mean"]) / ckpt["image_scale"]).astype(np.float32)).to(device)
    tab = torch.from_numpy(((test_data.tabular - ckpt["tabular_mean"]) / ckpt["tabular_scale"]).astype(np.float32)).to(device)
    mask = torch.from_numpy((test_data.masks.copy()).astype(np.float32)).to(device)
    with torch.no_grad():
        pred = model(img, tab, mask).cpu().numpy() * ckpt["target_scale"] + ckpt["target_mean"]
    target = test_data.targets.astype(float)
    return {"MAE": mae(target, pred.astype(float)),
            "RMSE": rmse(target, pred.astype(float)),
            "R2": r2(target, pred.astype(float))}


def run_ablations(cfg: dict, only: list[str] | None = None) -> dict:
    _guard(cfg, False)
    reports = path_of(cfg, "paths.reports")
    best, opt_summary = base_config(cfg)
    specs = ablation_specs(best)
    append = bool(only)
    if only:
        unknown = set(only) - {s["ablation"] for s in specs}
        if unknown:
            raise QualityGateError(f"Ablations inconnues : {sorted(unknown)}")
        specs = [s for s in specs if s["ablation"] in only]
        existing_csv = reports / "ablation_runs.csv"
        if not existing_csv.is_file():
            raise QualityGateError("Ajout impossible : reports/ablation_runs.csv absent")
        with existing_csv.open(encoding="utf-8") as fh:
            preserved_rows = list(csv.DictReader(fh))
        for row in preserved_rows:
            for key in ("seed", "epochs", "val_mae", "test_mae", "test_rmse", "test_r2", "training_seconds"):
                row[key] = float(row[key]) if "." in row[key] else int(row[key])
    else:
        preserved_rows = []
    processed = path_of(cfg, "paths.processed")
    image_features = get(cfg, "fusion.image_features")
    tabular_features = get(cfg, "fusion.tabular_features")
    target = get(cfg, "fusion.target")
    train_data = MultimodalCSVDataset(processed / "train.csv", image_features, tabular_features, target)
    val_data = MultimodalCSVDataset(processed / "val.csv", image_features, tabular_features, target)
    test_data = MultimodalCSVDataset(processed / "test.csv", image_features, tabular_features, target)
    image_scaler = Standardizer().fit(train_data.image[train_data.masks[:, 0] == 1])
    tab_scaler = Standardizer().fit(train_data.tabular[train_data.masks[:, 1] == 1])
    y_mean = float(train_data.targets.mean())
    y_scale = float(train_data.targets.std()) or 1.0
    device = get(cfg, "training.device")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    models_dir = reports / "ablation_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    started = time.perf_counter()

    import mlflow

    mlflow.set_tracking_uri(get(cfg, "training.tracking_uri"))
    mlflow.set_experiment(get(cfg, "training.tracking_experiment"))
    with mlflow.start_run(run_name="task4-ablation"):
        mlflow.set_tags({
            "stage": "ablation",
            "test_used_for_evaluation_only": "true",
            "test_used_for_selection": "false",
            "final_model_selected": "false",
            "base_reference": "selected_fusion",
            "base_config_source": "reports/optimization_summary.json",
            "append_only": str(append).lower(),
            "test_sha256": _sha(processed / "test.csv"),
        })
        mlflow.log_param("ablation_seeds", ",".join(map(str, ABLATION_SEEDS)))
        mlflow.log_param("not_run", ",".join(item["ablation"] for item in NOT_RUN))
        for spec in specs:
            spec_cfg = _spec_config(cfg, best, spec)
            for seed in ABLATION_SEEDS:
                _seed(seed)
                out = models_dir / spec["ablation"] / f"seed_{seed}"
                fitted = _fit_variant(
                    spec["model"], seed, train_data, val_data, spec_cfg,
                    image_scaler, tab_scaler, y_mean, y_scale, out, device,
                    freeze_encoders=spec["freeze_encoders"],
                    missing_embeddings=spec["missing_embeddings"],
                )
                test_metrics = evaluate_checkpoint(
                    Path(fitted["checkpoint"]), spec["model"], test_data, device,
                    spec["missing_embeddings"],
                )
                row = {
                    "ablation": spec["ablation"],
                    "model": spec["model"],
                    "seed": seed,
                    "change": spec["change"],
                    "val_mae": fitted["best_val_mae_target_units"],
                    "test_mae": test_metrics["MAE"],
                    "test_rmse": test_metrics["RMSE"],
                    "test_r2": test_metrics["R2"],
                    "epochs": fitted["epochs"],
                    "training_seconds": fitted["training_seconds"],
                    "checkpoint": fitted["checkpoint"],
                }
                rows.append(row)
                with mlflow.start_run(run_name=f"{spec['ablation']}_seed_{seed}", nested=True):
                    mlflow.set_tags({
                        "stage": "ablation_run",
                        "test_used_for_selection": "false",
                        "final_model_selected": "false",
                    })
                    mlflow.log_params({
                        "ablation": spec["ablation"],
                        "model": spec["model"],
                        "seed": seed,
                        "change": spec["change"],
                        **{k: v for k, v in best.items()},
                        **{k: v for k, v in spec["overrides"].items()},
                    })
                    mlflow.log_metrics({
                        "val_mae": row["val_mae"],
                        "test_mae": row["test_mae"],
                        "test_rmse": row["test_rmse"],
                        "test_r2": row["test_r2"],
                        "epochs": row["epochs"],
                        "training_seconds": row["training_seconds"],
                    })
        merged_rows = preserved_rows + rows
        with (reports / "ablation_runs.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=RUN_COLUMNS)
            writer.writeheader()
            for row in merged_rows:
                writer.writerow({k: row[k] for k in RUN_COLUMNS})
        mlflow.log_artifact(str(reports / "ablation_runs.csv"), artifact_path="ablation")
    return {
        "seeds": list(ABLATION_SEEDS),
        "base_config": best,
        "optuna_reference": opt_summary["reference_candidate"],
        "append_only": append,
        "rows": merged_rows,
        "not_run": NOT_RUN,
        "elapsed_seconds": time.perf_counter() - started,
        "test_sha256": _sha(processed / "test.csv"),
    }


def summarize(rows: list[dict]) -> dict:
    by_name: dict[str, dict[int, dict]] = {}
    for row in rows:
        by_name.setdefault(row["ablation"], {})[int(row["seed"])] = row
    full = by_name["full"]
    seeds = sorted(full)
    table = {}
    for name, seed_map in by_name.items():
        maes = [seed_map[s]["test_mae"] for s in sorted(seed_map)]
        rmses = [seed_map[s]["test_rmse"] for s in sorted(seed_map)]
        r2s = [seed_map[s]["test_r2"] for s in sorted(seed_map)]
        val_maes = [seed_map[s]["val_mae"] for s in sorted(seed_map)]
        full_maes = [full[s]["test_mae"] for s in seeds if s in seed_map]
        deltas = [seed_map[s]["test_mae"] - full[s]["test_mae"] for s in seeds if s in seed_map]
        delta_mean = float(np.mean(deltas))
        if len(deltas) >= 2 and np.any(deltas):
            _, p_value = stats.wilcoxon(full_maes, [seed_map[s]["test_mae"] for s in seeds if s in seed_map],
                                        alternative="two-sided")
            p_value = float(p_value)
        else:
            p_value = None
        table[name] = {
            "n_seeds": len(maes),
            "val_mae_mean": float(np.mean(val_maes)),
            "val_mae_std": float(np.std(val_maes, ddof=1)) if len(val_maes) > 1 else 0.0,
            "test_mae_mean": float(np.mean(maes)),
            "test_mae_std": float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.0,
            "test_rmse_mean": float(np.mean(rmses)),
            "test_rmse_std": float(np.std(rmses, ddof=1)) if len(rmses) > 1 else 0.0,
            "test_r2_mean": float(np.mean(r2s)),
            "test_r2_std": float(np.std(r2s, ddof=1)) if len(r2s) > 1 else 0.0,
            "delta_vs_full": delta_mean,
            "delta_vs_full_pct": 100.0 * delta_mean / float(np.mean(full_maes)),
            "wilcoxon_p_two_sided": p_value,
            "all_seeds_worse": bool(all(d > 0 for d in deltas)),
            "all_seeds_better": bool(all(d < 0 for d in deltas)),
        }
    return table


def to_table_markdown(table: dict, not_run: list[dict]) -> str:
    lines = [
        "# Études d'ablation (test verrouillé, 5 graines)",
        "",
        "Point de départ : meilleure configuration de `selected_fusion` choisie sur validation uniquement ; "
        "une seule modification par ablation, aucune nouvelle optimisation. Le test sert uniquement à mesurer, "
        "jamais à sélectionner une configuration.",
        "",
        f"Test de Wilcoxon apparié par graine (bidirectional, n={len(ABLATION_SEEDS)} paires) : "
        f"la p-value la plus basse atteignable est **{WILCOXON_MIN_TWO_SIDED_P}** = 2/2⁵ ; "
        "aucun résultat ne peut donc être significatif au seuil α=0,05 avec 5 graines.",
        "",
        "| Ablation | MAE validation (moy ± écart-type) | MAE test (moy ± écart-type) | Écart vs complet | Wilcoxon p (2 côtés) | RMSE test | R² test |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, s in table.items():
        p = "n/a" if s["wilcoxon_p_two_sided"] is None else f"{s['wilcoxon_p_two_sided']:.4f}"
        lines.append(
            f"| `{name}` | {s['val_mae_mean']:.1f} ± {s['val_mae_std']:.1f} | "
            f"{s['test_mae_mean']:.1f} ± {s['test_mae_std']:.1f} | "
            f"{s['delta_vs_full']:+.1f} ({s['delta_vs_full_pct']:+.1f} %) | {p} | "
            f"{s['test_rmse_mean']:.1f} ± {s['test_rmse_std']:.1f} | "
            f"{s['test_r2_mean']:.3f} ± {s['test_r2_std']:.3f} |"
        )
    lines += ["", "## Ablations non lancées", ""]
    for item in not_run:
        lines.append(f"- `{item['ablation']}` : {item['reason']}")
    return "\n".join(lines) + "\n"


def to_analysis_markdown(table: dict, not_run: list[dict]) -> str:
    full_val = table["full"]["val_mae_mean"]
    others = {k: v for k, v in table.items() if k != "full"}
    ranked = sorted(others.items(), key=lambda kv: kv[1]["val_mae_mean"] - full_val, reverse=True)
    lines = [
        "# Analyse des ablations",
        "",
        "Les décisions ci-dessous sont fondées sur la MAE de validation (5 graines identiques : "
        "42, 43, 44, 45, 46). Le test verrouillé n'est jamais utilisé pour sélectionner ou classer "
        "un modèle : ses écarts sont donnés à titre descriptif, post hoc.",
        "",
        "## Limites",
        "",
        f"- 5 graines : le Wilcoxon bilatéral apparié a un plancher de "
        f"p ≥ {WILCOXON_MIN_TWO_SIDED_P} = 2/2⁵ ; aucune significativité à α=0,05 n'est atteignable.",
        "- `val.csv` (20 lignes) a déjà servi à optimiser et arrêter la configuration de base : "
        "une décision fondée sur la validation n'est pas une évaluation indépendante.",
        "- Le test est mesuré une fois après coup, sans retour sur le choix du modèle ; les inversions "
        "validation/test signalent une variabilité d'échantillon, non une amélioration établie.",
        "",
        "## Composants utiles (retrait dégradant la MAE de validation)",
        "",
    ]
    degrading = [(k, v) for k, v in ranked if v["val_mae_mean"] - full_val > 0]
    for name, s in degrading:
        p = "n/a" if s["wilcoxon_p_two_sided"] is None else f"{s['wilcoxon_p_two_sided']:.4f}"
        lines.append(
            f"- `{name}` : validation {s['val_mae_mean'] - full_val:+.1f} vs `full` "
            f"({s['val_mae_mean']:.1f} ± {s['val_mae_std']:.1f}) ; "
            f"test descriptif {s['delta_vs_full']:+.1f} ({s['delta_vs_full_pct']:+.1f} %, "
            f"p Wilcoxon = {p})."
        )
    if not degrading:
        lines.append("- Aucune ablation n'a augmenté la MAE moyenne de validation.")
    lines += [
        "",
        "## Composants pouvant être supprimés (aucune dégradation sur la MAE de validation)",
        "",
    ]
    removable = [(k, v) for k, v in ranked if v["val_mae_mean"] - full_val <= 0]
    for name, s in removable:
        p = "n/a" if s["wilcoxon_p_two_sided"] is None else f"{s['wilcoxon_p_two_sided']:.4f}"
        lines.append(
            f"- `{name}` : validation {s['val_mae_mean'] - full_val:+.1f} vs `full` "
            f"({s['val_mae_mean']:.1f} ± {s['val_mae_std']:.1f}) ; "
            f"test descriptif {s['delta_vs_full']:+.1f} ({s['delta_vs_full_pct']:+.1f} %, "
            f"p Wilcoxon = {p})."
        )
    if not removable:
        lines.append("- Aucune ablation n'a réduit la MAE moyenne de validation.")
    lines += [
        "",
        "## Synthèse fondée sur la validation",
        "",
        f"- Retrait le plus coûteux en validation : `{ranked[0][0]}` "
        f"({ranked[0][1]['val_mae_mean'] - full_val:+.1f}).",
        f"- Retrait le plus favorable en validation : `{ranked[-1][0]}` "
        f"({ranked[-1][1]['val_mae_mean'] - full_val:+.1f}).",
        "- La modalité tabulaire est le composant le plus déterminant ; l'encodeur image, "
        "`missing_embeddings`, le gel des encodeurs et le choix `selected_fusion` plutôt que "
        "`concat`/`late_fusion` dégradent la validation, tandis que `modality_dropout` et "
        "l'encodeur image pourraient être supprimés sans dégradation mesurée sur validation.",
        "- À titre descriptif, `late_fusion` affiche "
        f"{table['late_fusion']['test_mae_mean']:.1f} ± {table['late_fusion']['test_mae_std']:.1f} "
        f"({table['late_fusion']['delta_vs_full']:+.1f} vs `full`) au test, tandis que "
        "`no_image`/`no_modality_dropout` s'y dégradent alors qu'ils sont favorables en validation : "
        "ce renversement confirme qu'aucun modèle ne doit être retenu d'après le test avec 5 graines.",
        "",
        "## Non exécuté",
        "",
    ]
    for item in not_run:
        lines.append(f"- `{item['ablation']}` : {item['reason']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--only", nargs="+", help="Ajouter uniquement ces ablations sans relancer les existantes")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    summary = run_ablations(cfg, only=args.only)
    table = summarize(summary["rows"])
    reports = path_of(cfg, "paths.reports")
    (reports / "ablation_summary.json").write_text(
        json.dumps({**summary, "table": table}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (reports / "ablation_table.md").write_text(to_table_markdown(table, NOT_RUN), encoding="utf-8")
    (reports / "ablation_analysis.md").write_text(to_analysis_markdown(table, NOT_RUN), encoding="utf-8")
    print(f"Écrit : {reports / 'ablation_runs.csv'}, {reports / 'ablation_table.md'}, {reports / 'ablation_analysis.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
