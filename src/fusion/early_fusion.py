"""Prototype technique de fusion précoce (niveau caractéristiques).

Architecture : concaténation [h_image ; h_tabulaire] -> MLP -> rendement.
Les masques facultatifs multiplient chaque ligne d'une modalité par zéro ou un.
Ce masquage déterministe n'est ni appris, ni une attention, ni un modèle de
modalité manquante. Les poids sont initialisés aléatoirement et jamais entraînés.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.config import get, path_of
from src.errors import QualityGateError
from src.logging_utils import get_logger


class EarlyFusionModel:
    def __init__(self, n_image: int, n_tabular: int, hidden: int = 16, seed: int = 42):
        for name, value in (("n_image", n_image), ("n_tabular", n_tabular), ("hidden", hidden)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} doit être un entier strictement positif")
        self.n_image = n_image
        self.n_tabular = n_tabular
        rng = np.random.default_rng(seed)
        n_input = n_image + n_tabular
        self.W1 = rng.normal(0.0, 1.0 / np.sqrt(n_input), (n_input, hidden)).astype("float32")
        self.b1 = np.zeros(hidden, dtype="float32")
        self.W2 = rng.normal(0.0, 1.0 / np.sqrt(hidden), (hidden, 1)).astype("float32")
        self.b2 = np.zeros(1, dtype="float32")

    def forward(
        self,
        image: np.ndarray,
        tabular: np.ndarray,
        image_mask: np.ndarray | None = None,
        tabular_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        image = self._validate_matrix("image", image, self.n_image)
        tabular = self._validate_matrix("tabulaire", tabular, self.n_tabular)
        if image.shape[0] != tabular.shape[0]:
            raise ValueError(
                f"Tailles de batch incompatibles : image={image.shape[0]}, tabulaire={tabular.shape[0]}"
            )
        if image_mask is not None:
            image = image * self._validate_mask("image_mask", image_mask, image.shape[0])
        if tabular_mask is not None:
            tabular = tabular * self._validate_mask("tabular_mask", tabular_mask, tabular.shape[0])
        stacked = np.concatenate([image, tabular], axis=1)
        hidden = np.maximum(stacked @ self.W1 + self.b1, 0.0)
        output = (hidden @ self.W2 + self.b2).ravel()
        if not np.isfinite(output).all():
            raise ValueError("La passe avant a produit une sortie non finie")
        if output.shape != (image.shape[0],):
            raise ValueError(f"Forme de sortie incohérente : {output.shape}")
        return output

    @staticmethod
    def _validate_matrix(name: str, values: np.ndarray, expected_columns: int) -> np.ndarray:
        try:
            matrix = np.asarray(values, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Entrée {name} non convertible en matrice float32 : {exc}") from exc
        if matrix.ndim != 2:
            raise ValueError(f"Entrée {name} attendue en 2D (batch, caractéristiques), reçu {matrix.ndim}D")
        if matrix.shape[0] == 0:
            raise ValueError(f"Entrée {name} vide : le batch doit contenir au moins un échantillon")
        if matrix.shape[1] != expected_columns:
            raise ValueError(
                f"Nombre de caractéristiques {name} incorrect : attendu {expected_columns}, reçu {matrix.shape[1]}"
            )
        if not np.isfinite(matrix).all():
            raise ValueError(f"Entrée {name} contient une valeur NaN ou infinie")
        return matrix

    @staticmethod
    def _validate_mask(name: str, values: np.ndarray, batch_size: int) -> np.ndarray:
        try:
            mask = np.asarray(values, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Masque {name} invalide : {exc}") from exc
        if mask.shape == (batch_size,):
            mask = mask[:, None]
        if mask.shape != (batch_size, 1):
            raise ValueError(
                f"Masque {name} attendu de forme ({batch_size},) ou ({batch_size}, 1), reçu {mask.shape}"
            )
        if not np.isfinite(mask).all() or not np.isin(mask, (0.0, 1.0)).all():
            raise ValueError(f"Masque {name} doit contenir uniquement 0/1 finis")
        return mask


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _matrix(rows: list[dict[str, str]], columns: list[str]) -> np.ndarray:
    if not rows:
        raise QualityGateError("Impossible de préparer une matrice à partir de zéro ligne")
    for column in columns:
        if column not in rows[0]:
            raise QualityGateError(f"Colonne d'entrée absente : {column}")
    try:
        matrix = np.asarray([[float(row[column]) for column in columns] for row in rows], dtype="float32")
    except (TypeError, ValueError, OverflowError) as exc:
        raise QualityGateError(f"Valeur d'entrée non numérique : {exc}") from exc
    if matrix.ndim != 2 or matrix.shape[1] != len(columns) or not np.isfinite(matrix).all():
        raise QualityGateError(f"Matrice d'entrée invalide ou non finie : colonnes={columns}")
    return matrix


def _fit_scaler(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if matrix.ndim != 2 or matrix.shape[0] == 0 or not np.isfinite(matrix).all():
        raise QualityGateError("Le scaler exige une matrice train 2D non vide et finie")
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std[std < 1e-8] = 1.0
    return mean, std


def run_fusion_check(cfg: dict) -> dict[str, Any]:
    log = get_logger()
    processed = path_of(cfg, "paths.processed")
    train_path, test_path = processed / "train.csv", processed / "test.csv"
    if not train_path.exists() or not test_path.exists():
        raise QualityGateError("Découpage train/test absent : lancer l'étape split")

    image_features = get(cfg, "fusion.image_features")
    tabular_features = get(cfg, "fusion.tabular_features")
    train_rows, test_rows = _read_rows(train_path), _read_rows(test_path)
    x_img_train, x_tab_train = _matrix(train_rows, image_features), _matrix(train_rows, tabular_features)
    x_img_test, x_tab_test = _matrix(test_rows, image_features), _matrix(test_rows, tabular_features)
    img_mean, img_std = _fit_scaler(x_img_train)
    tab_mean, tab_std = _fit_scaler(x_tab_train)
    x_img_test = (x_img_test - img_mean) / img_std
    x_tab_test = (x_tab_test - tab_mean) / tab_std

    model = EarlyFusionModel(
        n_image=len(image_features),
        n_tabular=len(tabular_features),
        hidden=get(cfg, "fusion.hidden", 16),
        seed=get(cfg, "project.seed", 42),
    )
    predictions = model.forward(x_img_test, x_tab_test)
    again = model.forward(x_img_test, x_tab_test)

    payload = {
        "approach": "random_weight_early_fusion_prototype_forward_check",
        "scientific_evaluation": False,
        "training_performed": False,
        "weights_trained": False,
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "image_features": image_features,
        "tabular_features": tabular_features,
        "concat_dim": len(image_features) + len(tabular_features),
        "hidden_dim": int(model.W1.shape[1]),
        "output_shape": list(predictions.shape),
        "output_finite": bool(np.isfinite(predictions).all()),
        "deterministic": bool(np.allclose(predictions, again)),
    }
    target_path = path_of(cfg, "paths.reports") / "fusion_forward.json"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info(
        "Fusion précoce : %d entraînement / %d test, dimension concaténée %d",
        payload["n_train"], payload["n_test"], payload["concat_dim"],
    )
    return payload
