"""CSV-backed dataset and train-only feature scaling."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class MultimodalCSVDataset(Dataset):
    def __init__(self, path: str | Path, image_features: list[str], tabular_features: list[str], target: str):
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"Dataset vide : {path}")
        self.image, self.tabular, self.masks, self.targets = [], [], [], []
        self.keys = []
        for index, row in enumerate(rows, start=2):
            try:
                def modality(columns):
                    raw = [row.get(c, "") for c in columns]
                    if all(value in (None, "") for value in raw):
                        return np.zeros(len(columns), dtype=np.float32), 0.0
                    if any(value in (None, "") for value in raw):
                        raise ValueError("modalité partiellement manquante")
                    return np.asarray([float(value) for value in raw], dtype=np.float32), 1.0
                img, img_mask = modality(image_features)
                tab, tab_mask = modality(tabular_features)
                y = float(row[target])
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"Donnée manquante ou non numérique ligne {index}: {exc}") from exc
            if not np.isfinite(img).all() or not np.isfinite(tab).all() or not np.isfinite(y):
                raise ValueError(f"Valeur non finie ligne {index}")
            if not (img_mask or tab_mask):
                raise ValueError(f"Les deux modalités sont absentes ligne {index}")
            self.image.append(img)
            self.tabular.append(tab)
            self.masks.append([img_mask, tab_mask])
            self.targets.append(y)
            self.keys.append({key: row.get(key, "") for key in ("Area", "Item", "Year")})
        self.image = np.stack(self.image)
        self.tabular = np.stack(self.tabular)
        self.targets = np.asarray(self.targets, dtype=np.float32)
        self.masks = np.asarray(self.masks, dtype=np.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return {
            "image": torch.from_numpy(getattr(self, "scaled_image", self.image)[index].copy()),
            "tabular": torch.from_numpy(getattr(self, "scaled_tabular", self.tabular)[index].copy()),
            "mask": torch.from_numpy(self.masks[index].copy()),
            "target": torch.tensor(getattr(self, "scaled_targets", self.targets)[index], dtype=torch.float32),
            "key": self.keys[index],
        }

    def standardize(self, image_scaler, tabular_scaler, target_mean: float, target_scale: float):
        """Apply train-fitted scalers while retaining raw arrays and sample identifiers."""
        self.scaled_image = image_scaler.transform(self.image)
        self.scaled_tabular = tabular_scaler.transform(self.tabular)
        self.scaled_targets = ((self.targets - target_mean) / target_scale).astype(np.float32)


class Standardizer:
    def fit(self, values: np.ndarray):
        if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
            raise ValueError("Standardisation attend une matrice train 2D, non vide et finie")
        self.mean = values.mean(0).astype(np.float32)
        self.scale = values.std(0).astype(np.float32)
        self.scale[self.scale < 1e-8] = 1.0
        return self

    def transform(self, values):
        if not hasattr(self, "mean"):
            raise ValueError("Standardizer non ajusté")
        return ((values - self.mean) / self.scale).astype(np.float32)
