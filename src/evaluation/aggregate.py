"""Agrège les résultats d'évaluation multi-graines (4 variantes × 3 graines) et produit :
- regroupement des prédictions par sample_id avec appariement modèles × graines
- tableau moyenne ± écart-type par modèle (MAE, RMSE, R²) et IC95 % bootstrap
- test de significativité (Wilcoxon apparié sur les observations, erreur moyennée sur les graines)
- export JSON + Markdown pour le rapport (Partie E)

Usage :
    python -m src.evaluation.aggregate --summary reports/evaluation_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

MODELS = ["image_only", "tabular_only", "simple_fusion", "selected_fusion"]
BOOTSTRAP_RESAMPLES = 10_000
MIN_CLUSTERS = 10
MODALITY_LABELS = {
    "image_only": "Image",
    "tabular_only": "Tabulaire",
    "simple_fusion": "Image + Tabulaire",
    "selected_fusion": "Image + Tabulaire",
}
METRICS = ("mae", "rmse", "r2")


def collect_from_summary(summary_path: Path) -> dict[str, dict[int, dict[str, object]]]:
    """Lit reports/evaluation_summary.json produit par src.evaluation.engine."""
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    models = payload.get("models", {})
    predictions = payload.get("predictions", {})
    out: dict[str, dict[int, dict[str, object]]] = {m: {} for m in MODELS}
    for model_name in MODELS:
        for seed_str, scenarios in models.get(model_name, {}).items():
            both = scenarios.get("both")
            if not both:
                continue
            row = {
                "mae": both.get("MAE"),
                "rmse": both.get("RMSE"),
                "r2": both.get("R2"),
            }
            individual = predictions.get(model_name, {}).get(seed_str, {}).get("both")
            if individual:
                target = np.asarray(individual.get("target", []), dtype=float)
                row["target"] = target
                row["prediction"] = np.asarray(individual.get("prediction", []), dtype=float)
                row["sample_id"] = individual.get("sample_id") or [
                    f"row_{index:06d}" for index in range(target.size)
                ]
                row["region"] = individual.get("region") or [""] * target.size
                row["year"] = individual.get("year") or [""] * target.size
            out[model_name][int(seed_str)] = row
    return out


def build_panel(data: dict[str, dict[int, dict[str, object]]],
                models: list[str] = MODELS) -> dict[str, dict]:
    """Regroupe toutes les prédictions par sample_id en conservant l'appariement modèles × graines."""
    panel: dict[str, dict] = {}
    for model in models:
        for seed, row in sorted(data.get(model, {}).items()):
            target, prediction = row.get("target"), row.get("prediction")
            if not isinstance(target, np.ndarray) or not isinstance(prediction, np.ndarray):
                continue
            if target.size == 0 or target.size != prediction.size:
                continue
            ids = row.get("sample_id") or [f"row_{index:06d}" for index in range(target.size)]
            regions = row.get("region") or [""] * target.size
            years = row.get("year") or [""] * target.size
            for index, sample_id in enumerate(ids):
                actual = float(target[index])
                entry = panel.setdefault(str(sample_id), {
                    "region": str(regions[index]),
                    "year": str(years[index]),
                    "target": actual,
                    "predictions": {name: {} for name in models},
                })
                if not np.isclose(entry["target"], actual, rtol=1e-9, atol=1e-6):
                    raise ValueError(f"Cible incohérente pour {sample_id} ({model}, graine {seed})")
                entry["predictions"][model][seed] = float(prediction[index])
    return dict(sorted(panel.items()))


def detect_clusters(panel: dict[str, dict]) -> dict:
    """Vérifie si les observations sont regroupées par région ou par année."""
    regions: dict[str, list[str]] = {}
    years: dict[str, list[str]] = {}
    for sample_id, entry in panel.items():
        if entry["region"]:
            regions.setdefault(entry["region"], []).append(sample_id)
        if entry["year"]:
            years.setdefault(entry["year"], []).append(sample_id)

    def describe(groups: dict[str, list[str]]) -> dict:
        sizes = sorted((len(ids) for ids in groups.values()), reverse=True)
        return {
            "n_groups": len(groups),
            "max_group_size": sizes[0] if sizes else 0,
            "repeated": any(size > 1 for size in sizes),
            "reliable_for_bootstrap": len(groups) >= MIN_CLUSTERS,
        }

    region_info, year_info = describe(regions), describe(years)
    recommended = (
        "region" if region_info["repeated"] and region_info["n_groups"] >= MIN_CLUSTERS
        else "year" if year_info["repeated"] and year_info["n_groups"] >= MIN_CLUSTERS
        else "observation"
    )
    return {
        "n_observations": len(panel),
        "by_region": region_info,
        "by_year": year_info,
        "recommended_unit": recommended,
    }


def common_seeds(panel: dict[str, dict], models: list[str] = MODELS) -> list[int]:
    seed_sets = [
        set(entry["predictions"][model])
        for entry in panel.values()
        for model in models
        if model in entry["predictions"] and entry["predictions"][model]
    ]
    return sorted(set.intersection(*seed_sets)) if seed_sets else []


def paired_ids(panel: dict[str, dict], seeds: list[int], models: list[str] = MODELS) -> list[str]:
    """Observations complètes et appariées sur tous les modèles et toutes les graines."""
    return [
        sample_id for sample_id, entry in panel.items()
        if all(model in entry["predictions"] and set(seeds) <= set(entry["predictions"][model])
               for model in models)
    ]


def _model_arrays(panel: dict[str, dict], model: str, ids: list[str], seeds: list[int]
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    entries = [panel[sample_id] for sample_id in ids]
    targets = np.asarray([entry["target"] for entry in entries], dtype=float)
    predictions = np.asarray(
        [[entry["predictions"][model][seed] for seed in seeds] for entry in entries], dtype=float
    )
    errors = np.abs(targets[:, None] - predictions)
    return errors, np.square(errors), targets


def _group_matrix(panel: dict[str, dict], unit: str, ids: list[str]) -> np.ndarray:
    """Matrice (n_groupes, taille_max) d'indices d'observations ; -1 pour le remplissage."""
    groups: dict[str, list[int]] = {}
    for index, sample_id in enumerate(ids):
        label = sample_id if unit == "observation" else panel[sample_id].get(unit, "")
        groups.setdefault(str(label or sample_id), []).append(index)
    width = max(len(indices) for indices in groups.values())
    matrix = np.full((len(groups), width), -1, dtype=int)
    for row, indices in enumerate(groups.values()):
        matrix[row, :len(indices)] = indices
    return matrix


def _bootstrap_ci_values(errors: np.ndarray, squared_errors: np.ndarray, targets: np.ndarray,
                         groups: np.ndarray, metric: str, seed: int) -> list[float] | None:
    """Bootstrap par observation ou par groupes, toutes les graines restant ensemble."""
    n_obs, n_seeds = errors.shape
    if n_obs < 2 or n_seeds < 1 or groups.size == 0:
        return None
    n_groups = groups.shape[0]
    rng = np.random.default_rng(seed)
    chosen = rng.integers(0, n_groups, size=(BOOTSTRAP_RESAMPLES, n_groups))
    indices = groups[chosen]
    valid = indices >= 0
    safe = np.where(valid, indices, 0)
    abs_err = errors[safe]
    sq_err = squared_errors[safe]
    tgt = targets[safe]
    mask = valid[..., None]
    n_terms = valid.sum(axis=(1, 2)) * n_seeds
    if metric == "mae":
        values = np.where(mask, abs_err, 0.0).sum(axis=(1, 2, 3)) / n_terms
    elif metric == "rmse":
        values = np.sqrt(np.where(mask, sq_err, 0.0).sum(axis=(1, 2, 3)) / n_terms)
    elif metric == "r2":
        residual = np.where(mask, sq_err, 0.0).sum(axis=(1, 2, 3))
        n_obs_resampled = valid.sum(axis=(1, 2))
        tgt_mean = np.where(valid, tgt, 0.0).sum(axis=(1, 2)) / n_obs_resampled
        centered = np.where(valid, tgt - tgt_mean[:, None, None], 0.0)
        total = n_seeds * np.square(centered).sum(axis=(1, 2))
        values = np.divide(residual, total, out=np.full_like(total, np.nan, dtype=float),
                           where=total > 0)
        values = 1.0 - values
    else:
        raise ValueError(f"Métrique bootstrap inconnue : {metric}")
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def bootstrap_cis(panel: dict[str, dict], ids: list[str], seeds: list[int],
                  clusters: dict, rng_seed: int = 1000) -> dict[str, dict[str, dict[str, list[float] | None]]]:
    """IC95 % par observation (graines ensemble) et, si pertinent, par groupes (région/année)."""
    units = ["observation"] + [
        unit for unit, key in (("region", "by_region"), ("year", "by_year"))
        if clusters[key]["repeated"]
    ]
    out: dict[str, dict[str, dict[str, list[float] | None]]] = {unit: {} for unit in units}
    for unit_index, unit in enumerate(units):
        groups = _group_matrix(panel, unit, ids)
        for model_index, model in enumerate(MODELS):
            errors, squared_errors, targets = _model_arrays(panel, model, ids, seeds)
            out[unit][model] = {
                metric: _bootstrap_ci_values(
                    errors, squared_errors, targets, groups, metric,
                    rng_seed + 100 * unit_index + 10 * model_index + METRICS.index(metric),
                )
                for metric in METRICS
            }
    return out


def resolve_bootstrap_unit(unit: str, clusters: dict) -> str:
    if unit == "auto":
        return clusters["recommended_unit"]
    if unit not in ("observation", "region", "year"):
        raise ValueError(f"Unité de bootstrap inconnue : {unit}")
    return unit


def summarize(data: dict[str, dict[int, dict[str, object]]],
              cis: dict[str, dict[str, dict[str, list[float] | None]]] | None = None,
              unit: str = "observation",
              n_observations: int = 0) -> list[dict]:
    rows = []
    for model_name in MODELS:
        seeds = sorted(data[model_name])
        maes = [data[model_name][s]["mae"] for s in seeds if data[model_name][s].get("mae") is not None]
        rmses = [data[model_name][s]["rmse"] for s in seeds if data[model_name][s].get("rmse") is not None]
        r2s = [data[model_name][s]["r2"] for s in seeds if data[model_name][s].get("r2") is not None]
        if not maes:
            continue
        by_unit = {u: values[model_name] for u, values in (cis or {}).items()}
        chosen = by_unit.get(unit, {})
        rows.append({
            "model": model_name,
            "n_seeds": len(maes),
            "n_observations": n_observations,
            "mae_mean": float(np.mean(maes)),
            "mae_std": float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.0,
            "mae_ci95": chosen.get("mae"),
            "rmse_mean": float(np.mean(rmses)) if rmses else None,
            "rmse_std": float(np.std(rmses, ddof=1)) if len(rmses) > 1 else 0.0,
            "rmse_ci95": chosen.get("rmse"),
            "r2_mean": float(np.mean(r2s)) if r2s else None,
            "r2_std": float(np.std(r2s, ddof=1)) if len(r2s) > 1 else 0.0,
            "r2_ci95": chosen.get("r2"),
            "ci95_by_unit": by_unit,
        })
    return rows


def paired_mean_errors(panel: dict[str, dict], left: str, right: str, seeds: list[int]
                       ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Erreur absolue moyennée sur les graines pour chaque observation appariée."""
    ids = [sample_id for sample_id, entry in panel.items()
           if all(model in entry["predictions"] and set(seeds) <= set(entry["predictions"][model])
                  for model in (left, right))]
    left_errors = np.asarray([
        np.mean([abs(panel[sid]["target"] - panel[sid]["predictions"][left][seed]) for seed in seeds])
        for sid in ids
    ], dtype=float)
    right_errors = np.asarray([
        np.mean([abs(panel[sid]["target"] - panel[sid]["predictions"][right][seed]) for seed in seeds])
        for sid in ids
    ], dtype=float)
    return left_errors, right_errors, ids


def pairwise_wilcoxon(panel: dict[str, dict], seeds: list[int]) -> dict:
    """Wilcoxon apparié sur les observations (erreur moyenne sur les graines), Holm-correcté."""
    results = {}
    for i, left in enumerate(MODELS):
        for right in MODELS[i + 1:]:
            left_errors, right_errors, ids = paired_mean_errors(panel, left, right, seeds)
            if left_errors.size < 2:
                continue
            differences = left_errors - right_errors
            if not np.any(differences):
                continue
            try:
                statistic, p_value = stats.wilcoxon(left_errors, right_errors, alternative="two-sided")
            except ValueError:
                continue
            results[f"{left}_vs_{right}"] = {
                "model_a": left,
                "model_b": right,
                "unit": "observation",
                "error": "mean_absolute_error_across_seeds",
                "n_pairs": int(left_errors.size),
                "n_seeds_averaged": len(seeds),
                "mean_difference": float(np.mean(differences)),
                "wilcoxon_stat": float(statistic),
                "p_value_raw": float(p_value),
            }
    ordered = sorted(results, key=lambda key: results[key]["p_value_raw"])
    previous = 0.0
    total = len(ordered)
    for rank, key in enumerate(ordered):
        adjusted = min(1.0, (total - rank) * results[key]["p_value_raw"])
        adjusted = max(previous, adjusted)
        results[key]["p_value_holm"] = float(adjusted)
        results[key]["significant_5pct"] = bool(adjusted < 0.05)
        previous = adjusted
    return results


def significance(pairwise: dict, best_unimodal: str) -> dict:
    """Comparaison des fusions au meilleur unimodal à partir des tests appariés par observation."""
    results = {}
    for model_name in ("simple_fusion", "selected_fusion"):
        key = f"{best_unimodal}_vs_{model_name}"
        if key not in pairwise:
            key = f"{model_name}_vs_{best_unimodal}"
        if key in pairwise:
            comparison = pairwise[key]
            results[model_name] = {
                "wilcoxon_stat": comparison["wilcoxon_stat"],
                "p_value": comparison["p_value_holm"],
                "significant_5pct": comparison["significant_5pct"],
                "n_pairs": comparison["n_pairs"],
            }
    return results


def to_markdown(rows: list[dict], sig: dict, best_unimodal: str | None,
                pairwise: dict | None = None, bootstrap: dict | None = None) -> str:
    lines = []
    if bootstrap:
        clusters = bootstrap["clusters"]
        lines.append(
            f"Agrégation par `sample_id` : {bootstrap['n_observations']} observations appariées, "
            f"{bootstrap['n_seeds']} graines ; IC95 % par bootstrap "
            f"`{bootstrap['unit']}` ({bootstrap['resamples']} rééchantillonnages, graines conservées ensemble)."
        )
        lines.append(
            f"Regroupement détecté : {clusters['by_region']['n_groups']} régions "
            f"({clusters['by_region']['max_group_size']} observations/région) et "
            f"{clusters['by_year']['n_groups']} années ; "
            f"bootstrap par groupes recommandé : `{clusters['recommended_unit']}`."
        )
        lines.append("")
    lines.extend([
        "| Modèle | Modalités | MAE (moy ± écart-type, IC95%) | RMSE | R² | Graines |",
        "|---|---|---|---|---|---|",
    ])
    for row in rows:
        def fmt_ci(value):
            return f"[{value[0]:.3f}, {value[1]:.3f}]" if value else "n/a"

        rmse = (f"{row['rmse_mean']:.3f} {fmt_ci(row['rmse_ci95'])}"
                if row["rmse_mean"] is not None else "n/a")
        r2 = (f"{row['r2_mean']:.3f} {fmt_ci(row['r2_ci95'])}"
              if row["r2_mean"] is not None else "n/a")
        lines.append(
            f"| {row['model']} | {MODALITY_LABELS[row['model']]} | "
            f"{row['mae_mean']:.3f} ± {row['mae_std']:.3f} {fmt_ci(row['mae_ci95'])} | "
            f"{rmse} | {r2} | {row['n_seeds']} |"
        )
    if best_unimodal:
        lines.append("")
        lines.append(f"**Référence (meilleur unimodal) :** `{best_unimodal}`")
        for model_name, stat_row in sig.items():
            verdict = "significatif" if stat_row["significant_5pct"] else "non significatif"
            lines.append(
                f"- `{model_name}` vs `{best_unimodal}` : Wilcoxon p Holm = {stat_row['p_value']:.4f} → {verdict} (α=0,05)"
            )
    if pairwise:
        lines.append("")
        lines.append("**Comparaisons Wilcoxon pairwise (erreur moyenne par observation sur les graines, correction de Holm) :**")
        for name, stat_row in pairwise.items():
            verdict = "significatif" if stat_row["significant_5pct"] else "non significatif"
            lines.append(
                f"- `{name}` : p brut = {stat_row['p_value_raw']:.4f}, "
                f"p Holm = {stat_row['p_value_holm']:.4f} → {verdict} "
                f"(n={stat_row['n_pairs']} observations, α=0,05)"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Agrégation des résultats Tâche 4")
    ap.add_argument("--summary", default="reports/evaluation_summary.json")
    ap.add_argument("--out-json", default="reports/partie_e_summary.json")
    ap.add_argument("--out-md", default="reports/partie_e_table.md")
    ap.add_argument("--bootstrap-unit", default="auto", choices=["auto", "observation", "region", "year"],
                    help="Unité de rééchantillonnage des IC95 %% (auto sélectionne les groupes si pertinents)")
    args = ap.parse_args(argv)

    summary_path = Path(args.summary)
    if not summary_path.is_file():
        raise SystemExit(f"Fichier d'évaluation introuvable : {summary_path}")

    data = collect_from_summary(summary_path)
    panel = build_panel(data)
    clusters = detect_clusters(panel)
    seeds = common_seeds(panel)
    ids = paired_ids(panel, seeds)
    unit = resolve_bootstrap_unit(args.bootstrap_unit, clusters)
    cis = bootstrap_cis(panel, ids, seeds, clusters)
    rows = summarize(data, cis, unit, len(ids))
    unimodals = [r for r in rows if r["model"] in ("image_only", "tabular_only")]
    best = min(unimodals, key=lambda r: r["mae_mean"])["model"] if unimodals else None
    pairwise = pairwise_wilcoxon(panel, seeds)
    sig = significance(pairwise, best) if best else {}

    bootstrap_info = {
        "resamples": BOOTSTRAP_RESAMPLES,
        "confidence": 0.95,
        "unit": unit,
        "available_units": sorted(cis),
        "n_observations": len(ids),
        "n_seeds": len(seeds),
        "seeds_kept_together": True,
        "clusters": clusters,
        "ci95_by_unit": cis,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"rows": rows, "best_unimodal": best, "significance": sig,
                    "wilcoxon_pairwise": pairwise, "observations": clusters,
                    "bootstrap": bootstrap_info},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    Path(args.out_md).write_text(to_markdown(rows, sig, best, pairwise, bootstrap_info), encoding="utf-8")
    print(f"Écrit : {args.out_json} et {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
