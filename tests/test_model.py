"""Tests unitaires du modèle exigés par la Partie C.3 de la Tâche 4."""
import torch

from src.training.models import build_model

N_IMAGE = 7      # 7 statistiques NDVI (cf. params.yaml)
N_TABULAR = 4    # rain_mm, avg_temp, soil_wetness, solar_rad
HIDDEN = 16
LATENT = 16
DROPOUT = 0.0    # 0.0 pour rendre les tests déterministes


def _make_model(name="selected_fusion"):
    return build_model(
        name=name,
        n_image=N_IMAGE,
        n_tabular=N_TABULAR,
        hidden=HIDDEN,
        latent=LATENT,
        dropout=DROPOUT,
    )


def _make_batch(n=8):
    return (
        torch.randn(n, N_IMAGE),
        torch.randn(n, N_TABULAR),
        torch.ones(n, 2),
    )


def test_forward_dimensions():
    """La passe avant renvoie la forme attendue pour un batch réel."""
    torch.manual_seed(0)
    model = _make_model("selected_fusion")
    model.eval()
    image, tabular, mask = _make_batch(n=8)
    with torch.no_grad():
        out = model(image, tabular, mask)
    assert out.shape == (8,)
    assert torch.isfinite(out).all()


def test_missing_modality_forward():
    """La passe avant fonctionne lorsqu'une modalité est absente."""
    torch.manual_seed(0)
    model = _make_model("selected_fusion")
    model.eval()
    image, tabular, mask = _make_batch(n=8)
    mask[:, 0] = 0
    with torch.no_grad():
        out = model(image, tabular, mask)
    assert out.shape == (8,)
    assert torch.isfinite(out).all()


def test_overfit_single_batch():
    """La perte tend vers zéro sur un petit batch en quelques dizaines d'itérations."""
    torch.manual_seed(0)
    model = _make_model("selected_fusion")
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = torch.nn.MSELoss()
    image, tabular, mask = _make_batch(n=8)
    y = torch.randn(8)

    first_loss = None
    for _ in range(80):
        opt.zero_grad()
        pred = model(image, tabular, mask)
        loss = loss_fn(pred, y)
        if first_loss is None:
            first_loss = loss.item()
        loss.backward()
        opt.step()

    assert loss.item() < 0.05 * first_loss, (
        f"Sur-apprentissage insuffisant : {first_loss:.4f} → {loss.item():.4f}"
    )


def test_reproducibility_same_seed_cpu():
    """Deux exécutions avec la même graine donnent les mêmes résultats sur CPU."""
    def run_once():
        torch.manual_seed(123)
        model = _make_model("selected_fusion")
        model.eval()
        image, tabular, mask = _make_batch(n=4)
        with torch.no_grad():
            out = model(image, tabular, mask)
        return out

    a = run_once()
    b = run_once()
    torch.testing.assert_close(a, b, rtol=0, atol=1e-6)


def test_all_variants_build():
    """Les quatre variantes se construisent et font une passe avant."""
    torch.manual_seed(0)
    for name in ("image_only", "tabular_only", "simple_fusion", "selected_fusion"):
        model = _make_model(name)
        model.eval()
        image, tabular, mask = _make_batch(n=4)
        with torch.no_grad():
            out = model(image, tabular, mask)
        assert out.shape == (4,), f"{name}: shape inattendue {out.shape}"
        assert torch.isfinite(out).all(), f"{name}: sorties non finies"