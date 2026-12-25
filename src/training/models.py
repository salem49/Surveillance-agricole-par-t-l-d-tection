"""Small modality-specific regressors and fusion models."""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, n_inputs: int, hidden: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_inputs, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def forward(self, image: torch.Tensor, tabular: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ImageOnly(MLP):
    def __init__(self, n_image: int, hidden: int, dropout: float):
        super().__init__(n_image, hidden, dropout)

    def forward(self, image, tabular, mask):
        return self.layers(image * mask[:, 0:1]).squeeze(-1)


class TabularOnly(MLP):
    def __init__(self, n_tabular: int, hidden: int, dropout: float):
        super().__init__(n_tabular, hidden, dropout)

    def forward(self, image, tabular, mask):
        return self.layers(tabular * mask[:, 1:2]).squeeze(-1)


class SimpleFusion(MLP):
    """Early feature concatenation with explicit presence flags."""
    def __init__(self, n_image: int, n_tabular: int, hidden: int, dropout: float):
        super().__init__(n_image + n_tabular + 2, hidden, dropout)
        self.n_image = n_image

    def forward(self, image, tabular, mask):
        return self.layers(torch.cat((image * mask[:, 0:1], tabular * mask[:, 1:2], mask), dim=1)).squeeze(-1)


class SelectedFusion(nn.Module):
    """Separate encoders, learned missing-modality embeddings, latent concatenation."""
    def __init__(self, n_image: int, n_tabular: int, latent: int, dropout: float,
                 missing_embeddings: bool = True):
        super().__init__()
        self.image_encoder = nn.Sequential(nn.Linear(n_image, latent), nn.ReLU(), nn.Dropout(dropout))
        self.tabular_encoder = nn.Sequential(nn.Linear(n_tabular, latent), nn.ReLU(), nn.Dropout(dropout))
        self.missing_embeddings = missing_embeddings
        if missing_embeddings:
            self.missing_image = nn.Parameter(torch.zeros(latent))
            self.missing_tabular = nn.Parameter(torch.zeros(latent))
        self.head = nn.Sequential(nn.Linear(2 * latent + 2, latent), nn.ReLU(), nn.Dropout(dropout), nn.Linear(latent, 1))

    def forward(self, image, tabular, mask):
        mi, mt = mask[:, 0:1], mask[:, 1:2]
        if self.missing_embeddings:
            zi = self.image_encoder(image) * mi + self.missing_image.unsqueeze(0) * (1 - mi)
            zt = self.tabular_encoder(tabular) * mt + self.missing_tabular.unsqueeze(0) * (1 - mt)
        else:
            zi = self.image_encoder(image) * mi
            zt = self.tabular_encoder(tabular) * mt
        return self.head(torch.cat((zi, zt, mask), dim=1)).squeeze(-1)


class LateFusion(nn.Module):
    """Same separate encoders, one regression head per modality, mean of available predictions."""
    def __init__(self, n_image: int, n_tabular: int, latent: int, dropout: float):
        super().__init__()
        self.image_encoder = nn.Sequential(nn.Linear(n_image, latent), nn.ReLU(), nn.Dropout(dropout))
        self.tabular_encoder = nn.Sequential(nn.Linear(n_tabular, latent), nn.ReLU(), nn.Dropout(dropout))
        self.image_head = nn.Linear(latent, 1)
        self.tabular_head = nn.Linear(latent, 1)

    def forward(self, image, tabular, mask):
        mi, mt = mask[:, 0:1], mask[:, 1:2]
        pred_i = self.image_head(self.image_encoder(image)) * mi
        pred_t = self.tabular_head(self.tabular_encoder(tabular)) * mt
        return ((pred_i + pred_t) / (mi + mt).clamp_min(1.0)).squeeze(-1)


def build_model(name: str, n_image: int, n_tabular: int, hidden: int, latent: int, dropout: float,
                missing_embeddings: bool = True):
    models = {
        "image_only": lambda: ImageOnly(n_image, hidden, dropout),
        "tabular_only": lambda: TabularOnly(n_tabular, hidden, dropout),
        "simple_fusion": lambda: SimpleFusion(n_image, n_tabular, hidden, dropout),
        "selected_fusion": lambda: SelectedFusion(n_image, n_tabular, latent, dropout, missing_embeddings),
        "late_fusion": lambda: LateFusion(n_image, n_tabular, latent, dropout),
    }
    try:
        return models[name]()
    except KeyError:
        raise ValueError(f"Modèle inconnu : {name}") from None
