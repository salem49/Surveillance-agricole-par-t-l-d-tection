"""Analyse des études Optuna et évaluation de stabilité sur 5 graines (validation uniquement).

Reprend les essais enregistrés dans `reports/optimization_trials.csv`, reconstruit une
étude Optuna par variante pour l'importance (fANOVA), l'historique et la sensibilité,
puis réévalue la meilleure configuration de chaque variante sur 5 graines en
validation uniquement. Le jeu de test verrouillé n'est jamais lu.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import optuna
from optuna.distributions import BaseDistribution, CategoricalDistribution, FloatDistribution

from src.config import get, load_config, path_of
from src.training.engine import _guard
from src.training.optimize import (
    ARCH_PARAM_BY_VARIANT,
    REFERENCE_VARIANT,
    _load_val_only_data,
    _scenario_maes_for_params,
)

EVAL_SEEDS = (42, 43, 44, 45, 46)
SHORT_TO_DOTTED = {
    "hidden": "fusion.hidden",
    "latent_dim": "model.latent_dim",
    "dropout": "model.dropout",
    "learning_rate": "training.learning_rate",
    "weight_decay": "training.weight_decay",
    "batch_size": "training.batch_size",
    "modality_dropout": "training.modality_dropout",
}
DOTTED_TO_SHORT = {v: k for k, v in SHORT_TO_DOTTED.items()}
NUMERIC_PARAMS = {"learning_rate", "weight_decay"}
SCENARIOS = ("both", "image_missing", "tabular_missing")


def _distributions(space: dict) -> dict[str, BaseDistribution]:
    dists: dict[str, BaseDistribution] = {}
    for key, values in space.items():
        if key in NUMERIC_PARAMS:
            dists[key] = FloatDistribution(float(min(values)), float(max(values)), log=True)
        else:
            dists[key] = CategoricalDistribution(list(values))
    return dists


def _coerce(short: str, raw: str):
    if short in NUMERIC_PARAMS or short in {"dropout", "modality_dropout"}:
        return float(raw)
    return int(raw)


def load_trials(reports: Path) -> dict[str, list[dict]]:
    by_variant: dict[str, list[dict]] = {}
    with (reports / "optimization_trials.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            params = {
                DOTTED_TO_SHORT[dotted]: _coerce(DOTTED_TO_SHORT[dotted], row[dotted])
                for dotted in DOTTED_TO_SHORT
                if row.get(dotted)
            }
            record = {
                "variant": row["variant"],
                "trial": int(row["trial"]),
                "state": row["state"],
                "value": float(row["val_mae_target_units"]) if row["val_mae_target_units"] else None,
                "epochs": int(row["epochs"]) if row["epochs"] else None,
                "params": params,
            }
            by_variant.setdefault(row["variant"], []).append(record)
    return by_variant


def reconstruct_study(rows: list[dict], space: dict) -> optuna.Study:
    dists = _distributions(space)
    study = optuna.create_study(direction="minimize")
    for row in rows:
        params = row["params"]
        study.add_trial(optuna.trial.create_trial(
            state=(optuna.trial.TrialState.COMPLETE if row["state"] == "COMPLETE"
                   else optuna.trial.TrialState.PRUNED),
            value=row["value"],
            params=params,
            distributions={k: dists[k] for k in params},
        ))
    return study


def _rank(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=float)
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and arr[order[j]] == arr[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2.0 + 1.0
        i = j
    return ranks


def _spearman(x: list[float], y: list[float]) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = float(np.corrcoef(_rank(x), _rank(y))[0, 1])
    return rho if np.isfinite(rho) else 0.0


def _summary(values: list[float]) -> dict:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "values": [float(v) for v in values],
    }


def history(rows: list[dict]) -> dict:
    complete = [r for r in sorted(rows, key=lambda r: r["trial"]) if r["state"] == "COMPLETE" and r["value"] is not None]
    pruned = sum(r["state"] == "PRUNED" for r in rows)
    if not complete:
        return {"n_trials": len(rows), "n_complete": 0, "n_pruned": pruned, "best_value": None}
    best_so_far = np.minimum.accumulate([r["value"] for r in complete])
    best = float(best_so_far[-1])
    first = float(complete[0]["value"])
    return {
        "n_trials": len(rows),
        "n_complete": len(complete),
        "n_pruned": pruned,
        "pruned_ratio": pruned / len(rows),
        "first_complete_value": first,
        "best_value": best,
        "best_trial": int(complete[int(np.argmin([r["value"] for r in complete]))]["trial"]),
        "trials_to_best": int(np.argmin(best_so_far)) + 1,
        "median_complete_value": float(np.median([r["value"] for r in complete])),
        "std_complete_value": float(np.std([r["value"] for r in complete], ddof=1)),
        "improvement_vs_first_pct": (first - best) / first * 100.0,
        "best_so_far": [float(v) for v in best_so_far],
    }


def importance(study: optuna.Study) -> dict:
    evaluator = optuna.importance.FanovaImportanceEvaluator(seed=42)
    try:
        values = optuna.importance.get_param_importances(study, evaluator=evaluator)
        method = "fanova"
    except (RuntimeError, ValueError):
        values = optuna.importance.get_param_importances(
            study, evaluator=optuna.importance.MeanDecreaseImpurityImportanceEvaluator(seed=42)
        )
        method = "mean_decrease_impurity"
    return {"method": method, "values": {k: float(v) for k, v in values.items()}}


def sensitivity(rows: list[dict], space: dict) -> dict:
    complete = [r for r in rows if r["state"] == "COMPLETE" and r["value"] is not None]
    result = {}
    for param, choices in space.items():
        present = [r for r in complete if param in r["params"]]
        if not present:
            continue
        xs = [r["params"][param] for r in present]
        ys = [r["value"] for r in present]
        by_choice = {}
        if param not in NUMERIC_PARAMS:
            for choice in choices:
                subset = [y for x, y in zip(xs, ys) if x == choice]
                if subset:
                    by_choice[str(choice)] = _summary(subset)
        if by_choice:
            means = [item["mean"] for item in by_choice.values()]
            best_choice = min(by_choice, key=lambda k: by_choice[k]["mean"])
            range_of_means = max(means) - min(means)
            range_pct = range_of_means / np.mean(means) * 100.0
        else:
            best_choice = None
            range_of_means = 0.0
            range_pct = 0.0
        result[param] = {
            "spearman_rho_vs_val_mae": _spearman(xs, ys),
            "by_choice": by_choice,
            "best_mean_choice": best_choice,
            "range_of_means": range_of_means,
            "range_of_means_pct": range_pct,
            "n_complete": len(present),
        }
    return result


def evaluate_best_configs(cfg: dict, payload: dict, seeds=EVAL_SEEDS) -> dict:
    data = _load_val_only_data(cfg)
    opt_cfg = get(cfg, "optimization")
    epochs = int(opt_cfg["max_epochs"])
    patience = int(opt_cfg["early_stopping_patience"])
    out = path_of(cfg, "paths.reports") / "optimization_trials" / "analysis"
    results = {}
    for variant in payload["variants"]:
        params = payload["per_variant"][variant]["best_params"]
        per_scenario = {scenario: [] for scenario in SCENARIOS}
        for seed in seeds:
            run = _scenario_maes_for_params(
                cfg, variant, params, epochs, patience, seed, data,
                out / f"{variant}_seed_{seed}",
            )
            for scenario in SCENARIOS:
                value = run["best_val_mae_target_units"] if scenario == "both" else run["scenarios"][scenario]
                per_scenario[scenario].append(float(value))
        results[variant] = {
            "params": params,
            "n_seeds": len(seeds),
            "seeds": list(seeds),
            "scenarios": {scenario: _summary(per_scenario[scenario]) for scenario in SCENARIOS},
        }
    return results


def boundary_hits(payload: dict, space: dict) -> dict:
    hits = {}
    for param, choices in space.items():
        values = [
            payload["per_variant"][variant]["best_params"][SHORT_TO_DOTTED[param]]
            for variant in payload["variants"]
            if SHORT_TO_DOTTED[param] in payload["per_variant"][variant]["best_params"]
        ]
        if not values:
            continue
        if param in NUMERIC_PARAMS:
            low, high = min(choices), max(choices)
            near = [v for v in values if v <= low * 1.1 or v >= high * 0.9]
        else:
            near = [v for v in values if v == min(choices) or v == max(choices)]
        hits[param] = {"n_at_boundary": len(near), "n_variants": len(values), "values": values}
    return hits


def search_space_justification(cfg: dict, payload: dict) -> dict:
    space = get(cfg, "optimization.search_space")
    return {
        "n_hyperparameters_per_variant": 6,
        "architecture_parameter": {
            variant: ARCH_PARAM_BY_VARIANT[variant][1] for variant in payload["variants"]
        },
        "shared_parameters": ["dropout", "learning_rate", "weight_decay", "batch_size", "modality_dropout"],
        "dataset_constraint": "100 lignes train, 20 lignes val ; 15 colonnes de features image/tabulaire",
        "rationale": {
            "hidden": "Grille 8/16/32/64 (puissances de 2) : 64 unités sur ~15 entrées donne ~1k paramètres, déjà >10 paramètres/ligne d'entraînement ; au-delà le risque de surapprentissage domine sur 100 lignes.",
            "latent_dim": "Grille 8/16/32 pour selected_fusion : deux encodeurs plus une tête de taille 2*latent+2 font croître le nombre de paramètres environ deux fois plus vite que hidden ; plafond plus bas pour rester comparable.",
            "dropout": "Grille 0 à 0,3 par pas de 0,05 : inclut la référence sans régularisation et évite le sous-apprentissage sur seulement 100 lignes train / 20 lignes val.",
            "modality_dropout": "Même grille pour simuler l'absence de modalité pendant l'entraînement sans supprimer une branche entière ; borné à 0,3 pour préserver l'apprentissage de chaque modalité.",
            "learning_rate": "Log-uniforme [1e-4, 5e-3] (facteur 50) : couvre une convergence lente jusqu'aux pas élevés utiles sur petits batchs, sans divergence sur 100 lignes.",
            "weight_decay": "Log-uniforme [1e-5, 1e-2] (facteur 1000) : de quasi-aucune à forte contraction pour 1k-3k paramètres sur 100 lignes.",
            "batch_size": "Grille 8/16/32/64 = 8 % à 64 % du jeu train ; 64 correspond au profil de référence, 8 ajoute du bruit SGD régularisant.",
        },
        "boundary_hits": boundary_hits(payload, space),
        "selection_bias_caveat": "Les meilleures configurations ont été choisies sur val.csv ; l'évaluation sur 5 graines mesure la stabilité d'entraînement et la robustesse aux masques sur ce même jeu de validation, pas une estimation sans biais de la généralisation (réservée au test verrouillé).",
    }


def analyze(cfg: dict, smoke_test_only: bool = False) -> dict:
    _guard(cfg, smoke_test_only)
    reports = path_of(cfg, "paths.reports")
    payload = json.loads((reports / "optimization_summary.json").read_text(encoding="utf-8"))
    space = get(cfg, "optimization.search_space")
    trials_by_variant = load_trials(reports)

    importance_by_variant = {}
    history_by_variant = {}
    sensitivity_by_variant = {}
    for variant in payload["variants"]:
        rows = trials_by_variant[variant]
        study = reconstruct_study(rows, space)
        importance_by_variant[variant] = importance(study)
        history_by_variant[variant] = history(rows)
        sensitivity_by_variant[variant] = sensitivity(rows, space)

    mean_importance = {}
    for key in space:
        values = [imp["values"].get(key, 0.0) for imp in importance_by_variant.values()]
        mean_importance[key] = float(np.mean(values))
    total = sum(mean_importance.values()) or 1.0
    mean_importance = {k: v / total for k, v in mean_importance.items()}

    seeds_eval = evaluate_best_configs(cfg, payload)
    justification = search_space_justification(cfg, payload)

    analysis = {
        "synthetic_test_only": bool(smoke_test_only),
        "scientific_evaluation": not smoke_test_only,
        "validation_only": True,
        "test_set_used": False,
        "final_model_selected": False,
        "promotion_status": "candidate_only",
        "seeds": list(EVAL_SEEDS),
        "evaluation_seeds_5": seeds_eval,
        "importance": {
            "method": importance_by_variant[REFERENCE_VARIANT]["method"],
            "by_variant": importance_by_variant,
            "mean_across_variants": mean_importance,
            "top_drivers": sorted(mean_importance, key=mean_importance.get, reverse=True)[:3],
        },
        "history": history_by_variant,
        "sensitivity": sensitivity_by_variant,
        "search_space": justification,
    }
    (reports / "optimization_analysis.json").write_text(
        json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (reports / "optimization_analysis.md").write_text(to_markdown(analysis), encoding="utf-8")

    import mlflow

    mlflow.set_tracking_uri(get(cfg, "training.tracking_uri"))
    mlflow.set_experiment(get(cfg, "training.tracking_experiment"))
    with mlflow.start_run(run_name="task4-hpo-analysis"):
        mlflow.set_tags({
            "stage": "hyperparameter_analysis",
            "validation_only": "true",
            "test_set_used": "false",
            "final_model_selected": "false",
            "synthetic_test_only": str(bool(smoke_test_only)).lower(),
        })
        mlflow.log_param("evaluation_seeds", ",".join(map(str, EVAL_SEEDS)))
        for variant, data in seeds_eval.items():
            m = data["scenarios"]["both"]
            mlflow.log_metric(f"{variant}.val_mae_both_mean_5seeds", m["mean"])
            mlflow.log_metric(f"{variant}.val_mae_both_std_5seeds", m["std"])
        for path in ("optimization_analysis.json", "optimization_analysis.md"):
            mlflow.log_artifact(str(reports / path), artifact_path="optimization")
    return analysis


def to_markdown(a: dict) -> str:
    lines = [
        "# Analyse Optuna et stabilité sur 5 graines (validation uniquement)",
        "",
        f"Graines : {', '.join(map(str, a['seeds']))}. Objectif et sélection sur `val.csv` uniquement ; "
        "`test.csv` n'est jamais lu (`test_set_used: false`). Les moyennes ± écarts-types sont calculées "
        "sur la MAE du meilleur checkpoint choisi en validation (écart-type empirique, `ddof=1`).",
        "",
        "## Meilleure configuration de chaque variante (5 graines, validation)",
        "",
        "| Variante | `both` moyenne ± écart-type | `image_missing` | `tabular_missing` |",
        "| --- | --- | --- | --- |",
    ]
    for variant, data in a["evaluation_seeds_5"].items():
        cells = [f"**{variant}**"]
        for scenario in SCENARIOS:
            s = data["scenarios"][scenario]
            cells.append(f"{s['mean']:.1f} ± {s['std']:.1f}")
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## Importance des hyperparamètres (Optuna fANOVA)", "",
              "| Paramètre | Importance moyenne sur les 4 variantes |"]
    lines.append("| --- | --- |")
    for key, value in sorted(a["importance"]["mean_across_variants"].items(),
                             key=lambda kv: kv[1], reverse=True):
        lines.append(f"| `{key}` | {value:.3f} |")
    lines += ["", "Par variante :"]
    for variant, imp in a["importance"]["by_variant"].items():
        top = ", ".join(f"`{k}`={v:.3f}" for k, v in
                        sorted(imp["values"].items(), key=lambda kv: kv[1], reverse=True)[:3])
        lines.append(f"- `{variant}` ({imp['method']}) : {top}")

    lines += ["", "## Historique et pruning", "",
              "| Variante | Essais | Prunés | Meilleure MAE val | Essai | Gain vs 1er essai |"]
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for variant, h in a["history"].items():
        lines.append(
            f"| `{variant}` | {h['n_trials']} | {h['n_pruned']} ({h['pruned_ratio']:.0%}) | "
            f"{h['best_value']:.1f} | #{h['best_trial']} | {h['improvement_vs_first_pct']:.1f} % |"
        )

    lines += ["", "## Sensibilité (corrélation de rang et écart des moyennes par choix)", ""]
    for variant, sens in a["sensitivity"].items():
        ranked = sorted(
            sens.items(),
            key=lambda kv: (kv[1]["range_of_means_pct"], abs(kv[1]["spearman_rho_vs_val_mae"])),
            reverse=True,
        )[:3]
        items = []
        for k, v in ranked:
            detail = f"ρ={v['spearman_rho_vs_val_mae']:+.2f}"
            if v["best_mean_choice"] is not None:
                detail += f", écart={v['range_of_means_pct']:.1f} %, meilleur={v['best_mean_choice']}"
            items.append(f"`{k}` ({detail})")
        lines.append(f"- `{variant}` : " + ", ".join(items))

    lines += ["", "## Justification de l'espace de recherche", "",
              f"Budget identique : {a['search_space']['n_hyperparameters_per_variant']} hyperparamètres par "
              "variante (1 paramètre d'architecture + 5 paramètres d'entraînement), "
              f"{a['search_space']['dataset_constraint']}.", ""]
    for key, text in a["search_space"]["rationale"].items():
        lines.append(f"- `{key}` : {text}")
    lines += ["", "### Paramètres au bord de la grille (à surveiller)", ""]
    for key, info in a["search_space"]["boundary_hits"].items():
        lines.append(f"- `{key}` : {info['n_at_boundary']}/{info['n_variants']} meilleures configurations au bord, "
                     f"valeurs {info['values']}")
    lines += ["", f"> {a['search_space']['selection_bias_caveat']}", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--smoke-test-only", action="store_true")
    args = ap.parse_args(argv)
    analysis = analyze(load_config(args.config), args.smoke_test_only)
    print(json.dumps({
        variant: f"{data['scenarios']['both']['mean']:.1f} ± {data['scenarios']['both']['std']:.1f}"
        for variant, data in analysis["evaluation_seeds_5"].items()
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
