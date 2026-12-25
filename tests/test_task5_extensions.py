"""Tests des modules Tâche 5 : analyse d'erreurs (A.5), robustesse (D), XAI (E) et sélection (F)."""

from __future__ import annotations

import copy
import csv
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import get, load_config, path_of
from src.evaluation.engine import evaluate
from src.evaluation.error_analysis import analyze_errors
from src.evaluation.explainability import (
    emap_interaction_analysis,
    exact_feature_shapley,
    integrated_gradients,
    modality_shapley,
    run_explainability,
)
from src.evaluation.robustness import run_robustness
from src.evaluation.select_model import _select_on_validation, select_final_model
from src.training.data import MultimodalCSVDataset
from src.training.engine import train
from src.training.models import SelectedFusion


def _setup_synthetic_trained_env(root: Path) -> dict:
    cfg = copy.deepcopy(load_config("configs/params.sample.yaml"))
    processed = root / "processed"
    reports = root / "reports"
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    cfg["paths"]["processed"] = str(processed)
    cfg["paths"]["reports"] = str(reports)
    cfg["training"]["epochs"] = 3
    cfg["training"]["seeds"] = [42]
    cfg["training"]["tracking_uri"] = f"sqlite:///{(root / 'mlflow.db').as_posix()}"

    img_cols = get(cfg, "fusion.image_features")
    tab_cols = get(cfg, "fusion.tabular_features")
    target = get(cfg, "fusion.target")
    header = ["Area", "Item", "Year", target, *img_cols, *tab_cols]
    rng = np.random.default_rng(123)
    for split, years in (("train", [2008, 2009]), ("val", [2010, 2011]), ("test", [2012, 2013])):
        with (processed / f"{split}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=header)
            writer.writeheader()
            for area_idx, area in enumerate(("Tunisia", "Morocco", "Algeria")):
                for year in years:
                    row = {"Area": area, "Item": "Wheat", "Year": year}
                    img_vals = rng.normal(0.5 + 0.1 * area_idx, 0.1, size=len(img_cols))
                    tab_vals = rng.normal(10.0 + 2.0 * area_idx, 1.0, size=len(tab_cols))
                    row[target] = float(20000.0 + 1500.0 * area_idx + 200.0 * tab_vals[0])
                    for name, val in zip(img_cols, img_vals):
                        row[name] = float(np.clip(val, 0.0, 1.0) if name == "masked_ratio" else val)
                    for name, val in zip(tab_cols, tab_vals):
                        row[name] = float(abs(val))
                    writer.writerow(row)

    gate = reports / "stage_stats" / "intermodal.json"
    gate.parent.mkdir(parents=True, exist_ok=True)
    gate.write_text('{"rows": 6}', encoding="utf-8")
    train(cfg, smoke_test_only=True)
    evaluate(cfg, smoke_test_only=True)
    return cfg


def test_task5_end_to_end_on_synthetic_smoke():
    base_cfg = load_config("configs/params.sample.yaml")
    root = (path_of(base_cfg, "paths.processed").parent / "task5_smoke").resolve()
    shutil.rmtree(root, ignore_errors=True)
    try:
        cfg = _setup_synthetic_trained_env(root)
        reports = Path(cfg["paths"]["reports"])

        err = analyze_errors(cfg, smoke_test_only=True)
        assert err["n_observations"] == 6
        assert err["synthetic_test_only"] is True
        assert (reports / "error_analysis.json").is_file()
        assert (reports / "error_analysis.md").is_file()
        assert Path(err["figure"]).is_file()

        rob = run_robustness(cfg, smoke_test_only=True)
        assert set(rob["missing_modalities"]["image"]) == {"0%", "25%", "50%", "100%"}
        assert set(rob["modality_mismatch"]) == {"0%", "25%", "50%", "100%"}
        assert "temporal_period" in rob["distribution_shift"]
        assert (reports / "robustness_summary.json").is_file()
        assert (reports / "robustness_report.md").is_file()
        assert Path(rob["figure"]).is_file()

        xai = run_explainability(cfg, smoke_test_only=True)
        assert xai["modality_shapley"]["share_image_pct"] + xai["modality_shapley"]["share_tabular_pct"] == pytest.approx(100.0)
        assert 0.0 <= xai["emap_interactions"]["additive_variance_share"] <= 1.0
        assert xai["intra_modality"]["ig_completeness_error"] >= 0.0
        assert (reports / "xai_summary.json").is_file()
        assert (reports / "xai_report.md").is_file()
        assert all(Path(p).is_file() for p in xai["figures"].values())

        sel = select_final_model(cfg, smoke_test_only=True)
        assert sel["selection_basis"] == "validation_only"
        assert sel["selected_variant"] in {"image_only", "tabular_only", "simple_fusion", "selected_fusion"}
        assert sel["compression"]["l1_pruning_30pct"]["achieved_sparsity"] > 0.2
        assert sel["mlflow_registry"]["registered_model_name"].endswith("-smoke")
        assert (reports / "final_model_selection.json").is_file()
        assert (reports / "model_card.md").is_file()
        assert (reports / "model_card.json").is_file()
        card = (reports / "model_card.md").read_text(encoding="utf-8")
        assert "Model Card" in card and "Compression" in card
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_shapley_and_ig_completeness_properties(tmp_path):
    torch.manual_seed(0)
    model = SelectedFusion(2, 2, latent=4, dropout=0.0).eval()
    ckpt = {
        "n_image": 2, "n_tabular": 2, "hidden": 4, "latent": 4, "dropout": 0.0,
        "image_mean": np.zeros(2, dtype=np.float32), "image_scale": np.ones(2, dtype=np.float32),
        "tabular_mean": np.zeros(2, dtype=np.float32), "tabular_scale": np.ones(2, dtype=np.float32),
        "target_mean": 100.0, "target_scale": 10.0,
    }
    csv_path = tmp_path / "mini.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["Area", "Item", "Year", "y", "i1", "i2", "t1", "t2"])
        w.writeheader()
        w.writerow({"Area": "A", "Item": "Wheat", "Year": 2023, "y": 110.0, "i1": 0.5, "i2": -0.3, "t1": 1.2, "t2": -0.7})
        w.writerow({"Area": "B", "Item": "Wheat", "Year": 2024, "y": 95.0, "i1": -0.2, "i2": 0.8, "t1": -0.5, "t2": 0.4})
    ds = MultimodalCSVDataset(csv_path, ["i1", "i2"], ["t1", "t2"], "y")

    ms = modality_shapley(model, ckpt, ds.image, ds.tabular, ds, "cpu")
    # Exact Shapley efficiency: phi_image + phi_tabular == v({I,T}) - v(empty)
    total_contrib = np.asarray(ms["phi_image"]) + np.asarray(ms["phi_tabular"])
    expected_diff = np.asarray(ms["v_11"]) - ms["v_empty"]
    assert np.allclose(total_contrib, expected_diff, atol=1e-4)

    emap = emap_interaction_analysis(model, ckpt, ds.image, ds.tabular, ds.targets.astype(float), "cpu")
    assert emap["additive_variance_share"] + emap["interaction_variance_share"] == pytest.approx(1.0, abs=1e-6)

    ig = integrated_gradients(model, ckpt, ds.image, ds.tabular, ds.masks, "cpu", steps=64)
    assert ig["mean_abs_completeness_error"] < 1.0

    shap = exact_feature_shapley(model, ckpt, ds.image, ds.tabular, ds.masks, "cpu")
    assert shap.shape == (2, 4)
    with torch.no_grad():
        f_x = model(torch.from_numpy(ds.image), torch.from_numpy(ds.tabular), torch.from_numpy(ds.masks)).numpy() * 10.0 + 100.0
        f_0 = model(torch.zeros_like(torch.from_numpy(ds.image)), torch.zeros_like(torch.from_numpy(ds.tabular)), torch.from_numpy(ds.masks)).numpy() * 10.0 + 100.0
    assert np.allclose(shap.sum(axis=1), f_x - f_0, atol=1e-3)


def test_select_on_validation_never_reads_test_csv(monkeypatch):
    base_cfg = load_config("configs/params.sample.yaml")
    root = (path_of(base_cfg, "paths.processed").parent / "select_val_only").resolve()
    shutil.rmtree(root, ignore_errors=True)
    try:
        cfg = _setup_synthetic_trained_env(root)
        processed = Path(cfg["paths"]["processed"])
        reports = Path(cfg["paths"]["reports"])
        real_open = Path.open

        def guarded_open(self, *args, **kwargs):
            if Path(self).name == "test.csv":
                raise AssertionError("test.csv ne doit pas être lu lors de la sélection du modèle")
            return real_open(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", guarded_open)
        val = MultimodalCSVDataset(
            processed / "val.csv",
            get(cfg, "fusion.image_features"),
            get(cfg, "fusion.tabular_features"),
            get(cfg, "fusion.target"),
        )
        variant, seed, cands, _ = _select_on_validation(cfg, reports, val, [42])
        assert variant in cands and seed == 42
        assert all("val_mae_mean" in c and "mae_mean" not in c for c in cands.values())
    finally:
        shutil.rmtree(root, ignore_errors=True)
