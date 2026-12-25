import pytest
import torch

from src.training.models import LateFusion, SimpleFusion, build_model


@pytest.mark.parametrize("mask", [[1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
def test_late_fusion_shapes_and_missing_modality(mask):
    torch.manual_seed(42)
    model = LateFusion(7, 4, 16, 0.1).eval()
    image = torch.randn(5, 7)
    tabular = torch.randn(5, 4)
    m = torch.tensor([mask], dtype=torch.float32).repeat(5, 1)
    with torch.no_grad():
        out = model(image, tabular, m)
        pred_i = model.image_head(model.image_encoder(image)).squeeze(-1)
        pred_t = model.tabular_head(model.tabular_encoder(tabular)).squeeze(-1)
    assert out.shape == (5,)
    assert torch.isfinite(out).all()
    if mask == [1.0, 1.0]:
        expected = 0.5 * (pred_i + pred_t)
    elif mask == [0.0, 1.0]:
        expected = pred_t
    else:
        expected = pred_i
    assert torch.allclose(out, expected, atol=1e-6)


def test_simple_fusion_is_not_late_fusion():
    model = build_model("simple_fusion", 7, 4, 32, 32, 0.0)
    assert isinstance(model, SimpleFusion)
    assert not isinstance(model, LateFusion)
    assert hasattr(model, "layers") and not hasattr(model, "image_head") and not hasattr(model, "tabular_head")
    late = build_model("late_fusion", 7, 4, 32, 32, 0.0)
    assert isinstance(late, LateFusion)
    assert late.image_encoder[0].out_features == 32 and late.tabular_encoder[0].out_features == 32
