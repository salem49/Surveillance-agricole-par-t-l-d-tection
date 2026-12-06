import json

import numpy as np
import pytest

from src.config import get, path_of
from src.fusion.early_fusion import EarlyFusionModel, run_fusion_check
from src.fusion.metrics import mae, r2, rmse


def test_forward_shape_and_determinism():
    model = EarlyFusionModel(n_image=7, n_tabular=3, hidden=8, seed=42)
    image = np.random.default_rng(0).normal(size=(5, 7)).astype("float32")
    tabular = np.random.default_rng(1).normal(size=(5, 3)).astype("float32")

    first = model.forward(image, tabular)
    second = model.forward(image, tabular)
    assert first.shape == (5,)
    assert np.allclose(first, second)
    assert np.isfinite(first).all()


def test_masked_modality_is_multiplied_by_zero():
    model = EarlyFusionModel(n_image=7, n_tabular=3, hidden=8, seed=42)
    image = np.ones((2, 7), dtype="float32")
    tabular = np.ones((2, 3), dtype="float32")
    without_tab = model.forward(image, tabular, tabular_mask=np.zeros(2))
    zero_tab = model.forward(image, np.zeros_like(tabular))
    assert np.allclose(without_tab, zero_tab)


def test_nan_values_are_rejected_explicitly():
    model = EarlyFusionModel(n_image=2, n_tabular=2, hidden=4, seed=0)
    image = np.array([[np.nan, 1.0]], dtype="float32")
    tabular = np.array([[0.5, 1.0]], dtype="float32")
    with pytest.raises(ValueError, match="NaN ou infinie"):
        model.forward(image, tabular)


@pytest.mark.parametrize(
    "bad_image",
    [np.ones((2, 3)), np.ones(3), np.empty((0, 2)), np.array([[np.inf, 0]])],
)
def test_forward_rejects_invalid_image_inputs(bad_image):
    model = EarlyFusionModel(n_image=2, n_tabular=2, hidden=4, seed=0)
    with pytest.raises(ValueError):
        model.forward(bad_image, np.ones((len(bad_image), 2)) if bad_image.ndim else np.ones((1, 2)))


def test_forward_rejects_batch_mismatch_and_invalid_masks():
    model = EarlyFusionModel(n_image=2, n_tabular=2, hidden=4, seed=0)
    with pytest.raises(ValueError, match="Tailles de batch incompatibles"):
        model.forward(np.ones((2, 2)), np.ones((1, 2)))
    with pytest.raises(ValueError, match="Masque tabular_mask"):
        model.forward(np.ones((2, 2)), np.ones((2, 2)), tabular_mask=np.array([0, 2]))


def test_forward_output_is_one_finite_value_per_sample():
    model = EarlyFusionModel(n_image=2, n_tabular=3, hidden=4, seed=0)
    output = model.forward(np.ones((4, 2)), np.ones((4, 3)))
    assert output.shape == (4,)
    assert np.isfinite(output).all()


def test_fusion_check_on_sample_pipeline(sample_cfg, sample_run):
    result = run_fusion_check(sample_cfg)
    assert result["concat_dim"] == len(get(sample_cfg, "fusion.image_features")) + len(
        get(sample_cfg, "fusion.tabular_features")
    )
    assert result["output_shape"] == [result["n_test"]]
    assert result["deterministic"] is True

    report = path_of(sample_cfg, "paths.reports") / "fusion_forward.json"
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["approach"] == "random_weight_early_fusion_prototype_forward_check"
    assert payload["scientific_evaluation"] is False
    assert payload["training_performed"] is False
    assert "baselines_forward" not in payload


def test_regression_metrics_on_hand_computable_example():
    actual = np.array([1.0, 2.0, 3.0])
    predicted = np.array([2.0, 2.0, 4.0])
    assert mae(actual, predicted) == pytest.approx(2 / 3)
    assert rmse(actual, predicted) == pytest.approx(np.sqrt(2 / 3))
    assert r2(actual, predicted) == pytest.approx(0.0)


def test_r2_is_undefined_for_constant_targets():
    assert r2(np.array([2.0, 2.0]), np.array([1.0, 3.0])) is None


@pytest.mark.parametrize("metric", [mae, rmse, r2])
def test_metrics_reject_invalid_vectors(metric):
    with pytest.raises(ValueError):
        metric(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="Longueurs incompatibles"):
        metric(np.array([1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="1D"):
        metric(np.ones((1, 2)), np.ones((1, 2)))
    with pytest.raises(ValueError, match="NaN ou infinies"):
        metric(np.array([1.0]), np.array([np.inf]))
