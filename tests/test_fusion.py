import json

import numpy as np
import pytest

from src.config import get, path_of
from src.fusion.early_fusion import EarlyFusionModel, run_fusion_check


def test_forward_shape_and_determinism():
    model = EarlyFusionModel(n_image=7, n_tabular=3, hidden=8, seed=42)
    image = np.random.default_rng(0).normal(size=(5, 7)).astype("float32")
    tabular = np.random.default_rng(1).normal(size=(5, 3)).astype("float32")

    first = model.forward(image, tabular)
    second = model.forward(image, tabular)
    assert first.shape == (5,)
    assert np.allclose(first, second)
    assert np.isfinite(first).all()


def test_missing_modality_is_zero_filled():
    model = EarlyFusionModel(n_image=7, n_tabular=3, hidden=8, seed=42)
    image = np.ones((2, 7), dtype="float32")
    tabular = np.ones((2, 3), dtype="float32")
    without_tab = model.forward(image, tabular, tabular_mask=np.zeros(2))
    zero_tab = model.forward(image, np.zeros_like(tabular))
    assert np.allclose(without_tab, zero_tab)


def test_nan_values_are_tolerated():
    model = EarlyFusionModel(n_image=2, n_tabular=2, hidden=4, seed=0)
    image = np.array([[np.nan, 1.0]], dtype="float32")
    tabular = np.array([[0.5, np.nan]], dtype="float32")
    assert np.isfinite(model.forward(image, tabular)).all()


def test_fusion_check_on_sample_pipeline(sample_cfg, sample_run):
    result = run_fusion_check(sample_cfg)
    assert result["concat_dim"] == len(get(sample_cfg, "fusion.image_features")) + len(
        get(sample_cfg, "fusion.tabular_features")
    )
    assert result["output_shape"] == [result["n_test"]]
    assert result["deterministic"] is True

    report = path_of(sample_cfg, "paths.reports") / "fusion_forward.json"
    assert json.loads(report.read_text(encoding="utf-8"))["approach"] == (
        "early_fusion_concat_mlp"
    )
