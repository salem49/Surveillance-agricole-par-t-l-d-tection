"""Démo en ligne de commande : prédictions du modèle retenu et tableau Partie E.

Usage :
    python src/demo.py --summary reports/tuned_eval/evaluation_summary.json \
        --table reports/tuned_eval/partie_e_table.md --reports-dir reports/tuned_eval --rows 5
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get, load_config, path_of  # noqa: E402
from src.training.models import build_model  # noqa: E402


def _load_rows(path: Path, image_features: list[str], tabular_features: list[str], target: str):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    image = np.asarray([[float(row[name]) for name in image_features] for row in rows], dtype=np.float32)
    tabular = np.asarray([[float(row[name]) for name in tabular_features] for row in rows], dtype=np.float32)
    truth = np.asarray([float(row[target]) for row in rows], dtype=np.float32)
    return rows, image, tabular, truth


def _predict(checkpoint_path: Path, image: np.ndarray, tabular: np.ndarray) -> np.ndarray:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(
        checkpoint["variant"],
        checkpoint["n_image"],
        checkpoint["n_tabular"],
        checkpoint["hidden"],
        checkpoint["latent"],
        checkpoint["dropout"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    x_img = (image - checkpoint["image_mean"]) / checkpoint["image_scale"]
    x_tab = (tabular - checkpoint["tabular_mean"]) / checkpoint["tabular_scale"]
    mask = np.ones((len(image), 2), dtype=np.float32)
    with torch.no_grad():
        prediction = model(
            torch.from_numpy(x_img.astype(np.float32)),
            torch.from_numpy(x_tab.astype(np.float32)),
            torch.from_numpy(mask),
        ).numpy()
    return prediction * checkpoint["target_scale"] + checkpoint["target_mean"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--summary", default="reports/tuned_eval/evaluation_summary.json")
    parser.add_argument("--table", default="reports/tuned_eval/partie_e_table.md")
    parser.add_argument("--reports-dir", default="reports/tuned_eval")
    parser.add_argument("--model", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--rows", type=int, default=5)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    reports_dir = Path(args.reports_dir) if args.reports_dir else path_of(cfg, "paths.reports")
    sel_file = reports_dir / "final_model_selection.json"
    sel_data = json.loads(sel_file.read_text(encoding="utf-8")) if sel_file.is_file() else {}
    model_name = args.model or sel_data.get("selected_variant", "selected_fusion")

    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    if model_name not in summary.get("models", {}):
        raise SystemExit(f"Modèle inconnu dans le résumé : {model_name}")
    default_seed = (
        int(sel_data["selected_seed"])
        if sel_data.get("selected_variant") == model_name and "selected_seed" in sel_data
        else int(sorted(summary["models"][model_name])[0])
    )
    seed = args.seed or default_seed
    checkpoint = reports_dir / "models" / f"seed_{seed}" / f"{model_name}.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint introuvable : {checkpoint}")

    image_features = get(cfg, "fusion.image_features")
    tabular_features = get(cfg, "fusion.tabular_features")
    target = get(cfg, "fusion.target")
    processed = path_of(cfg, "paths.processed")
    rows, image, tabular, truth = _load_rows(
        processed / "test.csv", image_features, tabular_features, target
    )
    prediction = _predict(checkpoint, image, tabular)

    print(f"=== Démo {model_name} (graine {seed}) — {len(rows)} observations de test ===")
    print(f"{'Area':<16} {'Year':<6} {'Réel':>12} {'Prédit':>12} {'Erreur':>10}")
    for index in range(min(args.rows, len(rows))):
        row = rows[index]
        print(
            f"{row['Area']:<16} {row['Year']:<6} {truth[index]:>12.1f} "
            f"{prediction[index]:>12.1f} {abs(prediction[index] - truth[index]):>10.1f}"
        )
    table = Path(args.table)
    if table.is_file():
        print("\n=== Tableau Partie A (agrégation statistique) ===")
        print(table.read_text(encoding="utf-8"))
    for label, report_name in (
        ("Optimisation HPO (validation)", "optimization_summary.json"),
        ("Robustesse", "robustness_report.md"),
        ("Explicabilité (XAI)", "xai_report.md"),
        ("Fiche modèle finale (Model Card)", "model_card.md"),
    ):
        report_path = reports_dir / report_name
        if not report_path.is_file():
            report_path = path_of(cfg, "paths.reports") / report_name
        if report_path.is_file():
            print(f"\n=== {label} ===")
            if report_path.suffix == ".json":
                opt = json.loads(report_path.read_text(encoding="utf-8"))
                print(json.dumps({
                    "reference_candidate": opt.get("reference_candidate"),
                    "best_val_mae_target_units": opt.get("best_val_mae_target_units"),
                    "best_params": opt.get("best_params"),
                }, indent=2, ensure_ascii=False))
            else:
                print("\n".join(report_path.read_text(encoding="utf-8").splitlines()[:24]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
