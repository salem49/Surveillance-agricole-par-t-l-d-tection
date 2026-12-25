"""Analyse quantitative et qualitative des erreurs sur le jeu de test verrouillé (Tâche 5, Partie A.5).

Croise `reports/evaluation_summary.json` et `data/processed/test.csv` pour étudier :
- la distribution des erreurs par observation (moyenne sur les graines),
- les pires et meilleures prédictions,
- le lien entre erreur, qualité image (`masked_ratio`), désaccord entre modalités et sous-groupes.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from src.config import load_config, path_of
from src.errors import QualityGateError
from src.evaluation.aggregate import build_panel, collect_from_summary, common_seeds, paired_ids
from src.training.engine import _guard

MEDITERRANEAN_NORTH_AFRICA = {
    "Algeria", "Egypt", "Greece", "Italy", "Morocco", "Spain", "Tunisia", "Turkey",
}


def _load_test_metadata(test_csv: Path) -> dict[str, dict[str, object]]:
    with test_csv.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    meta: dict[str, dict[str, object]] = {}
    for index, row in enumerate(rows):
        area = row.get("Area", "")
        item = row.get("Item", "")
        year = row.get("Year", "")
        sample_id = f"{area}|{item}|{year}" if any((area, item, year)) else f"row_{index:06d}"
        meta[sample_id] = {
            "Area": area,
            "Item": item,
            "Year": year,
            "yield_hg_ha": float(row["yield_hg_ha"]),
            "masked_ratio": float(row["masked_ratio"]) if row.get("masked_ratio") not in (None, "") else 0.0,
            "ndvi_mean": float(row["ndvi_mean"]) if row.get("ndvi_mean") not in (None, "") else 0.0,
            "rain_mm": float(row["rain_mm"]) if row.get("rain_mm") not in (None, "") else 0.0,
            "avg_temp": float(row["avg_temp"]) if row.get("avg_temp") not in (None, "") else 0.0,
            "macro_region": (
                "Méditerranée / Afrique du Nord"
                if area in MEDITERRANEAN_NORTH_AFRICA
                else "Europe tempérée / continentale"
            ),
        }
    return meta


def _safe_spearman(x: list[float], y: list[float]) -> dict[str, float | None]:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"rho": None, "p_value": None}
    rho, p_val = stats.spearmanr(x, y)
    return {
        "rho": float(rho) if np.isfinite(rho) else None,
        "p_value": float(p_val) if np.isfinite(p_val) else None,
    }


def analyze_errors(cfg: dict, summary_path: Path | None = None, smoke_test_only: bool = False) -> dict:
    _guard(cfg, smoke_test_only)
    reports = path_of(cfg, "paths.reports")
    processed = path_of(cfg, "paths.processed")
    summary_file = summary_path or (reports / "evaluation_summary.json")
    if not summary_file.is_file():
        raise QualityGateError(f"Résumé d'évaluation introuvable : {summary_file}")

    data = collect_from_summary(summary_file)
    panel = build_panel(data)
    seeds = common_seeds(panel)
    ids = paired_ids(panel, seeds)
    if not ids:
        raise QualityGateError("Aucune observation appariée pour l'analyse d'erreurs")
    meta = _load_test_metadata(processed / "test.csv")

    records: list[dict] = []
    for sample_id in ids:
        entry = panel[sample_id]
        target = float(entry["target"])
        preds = {
            model: float(np.mean([entry["predictions"][model][seed] for seed in seeds]))
            for model in ("image_only", "tabular_only", "simple_fusion", "selected_fusion")
            if model in entry["predictions"] and entry["predictions"][model]
        }
        err_selected = abs(target - preds["selected_fusion"])
        err_image = abs(target - preds["image_only"])
        err_tabular = abs(target - preds["tabular_only"])
        disagreement = abs(preds["image_only"] - preds["tabular_only"])
        info = meta.get(sample_id, {})
        records.append({
            "sample_id": sample_id,
            "region": entry["region"],
            "year": entry["year"],
            "macro_region": info.get("macro_region", "Autre"),
            "target": target,
            "pred_selected_fusion": preds["selected_fusion"],
            "pred_simple_fusion": preds["simple_fusion"],
            "pred_image_only": preds["image_only"],
            "pred_tabular_only": preds["tabular_only"],
            "abs_error_selected": err_selected,
            "signed_error_selected": preds["selected_fusion"] - target,
            "abs_error_image_only": err_image,
            "abs_error_tabular_only": err_tabular,
            "modality_disagreement": disagreement,
            "masked_ratio": float(info.get("masked_ratio", 0.0)),
            "ndvi_mean": float(info.get("ndvi_mean", 0.0)),
            "fusion_beats_best_unimodal": err_selected < min(err_image, err_tabular),
        })

    targets = np.asarray([r["target"] for r in records], dtype=float)
    q33, q67 = np.quantile(targets, [1.0 / 3.0, 2.0 / 3.0]) if len(targets) >= 3 else (targets.min(), targets.max())
    for rec in records:
        if rec["target"] <= q33:
            rec["yield_tertile"] = "Rendement faible"
        elif rec["target"] <= q67:
            rec["yield_tertile"] = "Rendement moyen"
        else:
            rec["yield_tertile"] = "Rendement élevé"

    by_error = sorted(records, key=lambda r: r["abs_error_selected"], reverse=True)
    worst_cases = by_error[: min(5, len(by_error))]
    best_cases = sorted(records, key=lambda r: r["abs_error_selected"])[: min(5, len(records))]

    def group_stats(key: str) -> dict[str, dict[str, float | int]]:
        groups: dict[str, list[dict]] = {}
        for rec in records:
            groups.setdefault(str(rec[key]), []).append(rec)
        out = {}
        for label, items in sorted(groups.items()):
            errs = [it["abs_error_selected"] for it in items]
            out[label] = {
                "n": len(items),
                "mae_selected": float(np.mean(errs)),
                "mae_std": float(np.std(errs, ddof=1)) if len(errs) > 1 else 0.0,
                "mae_tabular_only": float(np.mean([it["abs_error_tabular_only"] for it in items])),
                "mae_image_only": float(np.mean([it["abs_error_image_only"] for it in items])),
                "mean_disagreement": float(np.mean([it["modality_disagreement"] for it in items])),
                "mean_masked_ratio": float(np.mean([it["masked_ratio"] for it in items])),
            }
        return out

    errs_all = [r["abs_error_selected"] for r in records]
    correlations = {
        "error_vs_masked_ratio": _safe_spearman(errs_all, [r["masked_ratio"] for r in records]),
        "error_vs_modality_disagreement": _safe_spearman(errs_all, [r["modality_disagreement"] for r in records]),
        "error_vs_target": _safe_spearman(errs_all, [r["target"] for r in records]),
    }

    fig_dir = reports / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "error_analysis.png"
    _plot_errors(records, correlations, fig_path)

    payload = {
        "synthetic_test_only": bool(smoke_test_only),
        "scientific_evaluation": not smoke_test_only,
        "n_observations": len(records),
        "seeds": seeds,
        "overall": {
            "mae_mean": float(np.mean(errs_all)),
            "mae_median": float(np.median(errs_all)),
            "mae_p90": float(np.quantile(errs_all, 0.90)),
            "bias_mean": float(np.mean([r["signed_error_selected"] for r in records])),
            "fusion_beats_best_unimodal_pct": float(
                100.0 * np.mean([r["fusion_beats_best_unimodal"] for r in records])
            ),
        },
        "correlations": correlations,
        "subgroups": {
            "by_year": group_stats("year"),
            "by_macro_region": group_stats("macro_region"),
            "by_yield_tertile": group_stats("yield_tertile"),
        },
        "worst_cases": worst_cases,
        "best_cases": best_cases,
        "figure": str(fig_path),
    }

    (reports / "error_analysis.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (reports / "error_analysis.md").write_text(_to_markdown(payload), encoding="utf-8")
    return payload


def _plot_errors(records: list[dict], correlations: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    y_true = [r["target"] for r in records]
    y_pred = [r["pred_selected_fusion"] for r in records]
    lo, hi = min(y_true + y_pred), max(y_true + y_pred)
    axes[0].scatter(y_true, y_pred, alpha=0.8, color="#176b67")
    axes[0].plot([lo, hi], [lo, hi], "--", color="#173553", linewidth=1.2)
    axes[0].set_title("Réel vs Prédit (selected_fusion)")
    axes[0].set_xlabel("Rendement réel (hg/ha)")
    axes[0].set_ylabel("Rendement prédit (hg/ha)")

    disagreements = [r["modality_disagreement"] for r in records]
    errs = [r["abs_error_selected"] for r in records]
    axes[1].scatter(disagreements, errs, alpha=0.8, color="#d39222")
    rho = correlations["error_vs_modality_disagreement"]["rho"]
    axes[1].set_title(f"Désaccord inter-modal vs Erreur\n(Spearman ρ={rho:.2f})" if rho is not None else "Désaccord vs Erreur")
    axes[1].set_xlabel("|ImageOnly - TabularOnly| (hg/ha)")
    axes[1].set_ylabel("|Erreur| selected_fusion (hg/ha)")

    by_reg = sorted(records, key=lambda r: r["abs_error_selected"], reverse=True)[:10]
    labels = [f"{r['region']} {r['year']}" for r in by_reg][::-1]
    vals = [r["abs_error_selected"] for r in by_reg][::-1]
    axes[2].barh(labels, vals, color="#b84a39")
    axes[2].set_title("Top 10 des plus fortes erreurs")
    axes[2].set_xlabel("Erreur absolue (hg/ha)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _to_markdown(p: dict) -> str:
    lines = [
        "# Analyse d'erreurs sur le jeu de test verrouillé (Partie A.5)",
        "",
        f"Observations : **{p['n_observations']}** (graines {p['seeds']}). "
        f"MAE de l'ensemble (moyenne des {len(p['seeds'])} graines par observation) : **{p['overall']['mae_mean']:.1f} hg/ha**, "
        f"médiane : **{p['overall']['mae_median']:.1f}**, P90 : **{p['overall']['mae_p90']:.1f}**, "
        f"biais moyen : **{p['overall']['bias_mean']:+.1f}**. "
        f"`selected_fusion` bat les deux unimodaux sur **{p['overall']['fusion_beats_best_unimodal_pct']:.1f} %** des cas.",
        "",
        "## Corrélations avec la qualité et le désaccord",
        "",
    ]
    for name, c in p["correlations"].items():
        rho = "n/a" if c["rho"] is None else f"{c['rho']:+.3f} (p={c['p_value']:.4f})"
        lines.append(f"- `{name}` : Spearman ρ = {rho}")

    for group_title, key in (
        ("Sous-groupes par macro-région", "by_macro_region"),
        ("Sous-groupes par année", "by_year"),
        ("Sous-groupes par tertile de rendement", "by_yield_tertile"),
    ):
        lines += [
            "",
            f"## {group_title}",
            "",
            "| Groupe | n | MAE selected | MAE tabular_only | MAE image_only | Désaccord moyen | Masquage moyen |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for label, s in p["subgroups"][key].items():
            lines.append(
                f"| {label} | {s['n']} | {s['mae_selected']:.1f} | {s['mae_tabular_only']:.1f} | "
                f"{s['mae_image_only']:.1f} | {s['mean_disagreement']:.1f} | {100*s['mean_masked_ratio']:.1f}% |"
            )

    lines += [
        "",
        "## Pires erreurs (Top 5)",
        "",
        "| Observation | Réel | Prédit (`selected`) | Erreur | `image_only` | `tabular_only` | Désaccord | Masquage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in p["worst_cases"]:
        lines.append(
            f"| {r['sample_id']} | {r['target']:.0f} | {r['pred_selected_fusion']:.0f} | "
            f"{r['abs_error_selected']:.0f} | {r['pred_image_only']:.0f} | {r['pred_tabular_only']:.0f} | "
            f"{r['modality_disagreement']:.0f} | {100*r['masked_ratio']:.1f}% |"
        )

    lines += [
        "",
        "## Meilleures prédictions (Top 5)",
        "",
        "| Observation | Réel | Prédit (`selected`) | Erreur | `image_only` | `tabular_only` | Désaccord | Masquage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in p["best_cases"]:
        lines.append(
            f"| {r['sample_id']} | {r['target']:.0f} | {r['pred_selected_fusion']:.0f} | "
            f"{r['abs_error_selected']:.0f} | {r['pred_image_only']:.0f} | {r['pred_tabular_only']:.0f} | "
            f"{r['modality_disagreement']:.0f} | {100*r['masked_ratio']:.1f}% |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--summary", default=None)
    ap.add_argument("--smoke-test-only", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    summary_path = Path(args.summary) if args.summary else None
    payload = analyze_errors(cfg, summary_path=summary_path, smoke_test_only=args.smoke_test_only)
    print(json.dumps({
        "n_observations": payload["n_observations"],
        "mae_mean": payload["overall"]["mae_mean"],
        "worst_case": payload["worst_cases"][0]["sample_id"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
