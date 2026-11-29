"""Prototype de fusion précoce (niveau caractéristiques) + baselines unimodales.

Architecture : concaténation [h_image ; h_tabulaire] -> MLP -> rendement.
Les modalités manquantes sont remplacées par des zéros (le biais apprend le jeton absent).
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
        image = np.nan_to_num(np.asarray(image, dtype="float32"))
        tabular = np.nan_to_num(np.asarray(tabular, dtype="float32"))
        if image_mask is not None:
            image = image * np.asarray(image_mask, dtype="float32").reshape(-1, 1)
        if tabular_mask is not None:
            tabular = tabular * np.asarray(tabular_mask, dtype="float32").reshape(-1, 1)
        stacked = np.concatenate([image, tabular], axis=1)
        hidden = np.maximum(stacked @ self.W1 + self.b1, 0.0)
        return (hidden @ self.W2 + self.b2).ravel()


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _matrix(rows: list[dict[str, str]], columns: list[str]) -> np.ndarray:
    return np.array([[float(row[column]) for column in columns] for row in rows], dtype="float32")


def _fit_scaler(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
    target = get(cfg, "fusion.target")

    train_rows, test_rows = _read_rows(train_path), _read_rows(test_path)
    x_img_train, x_tab_train = _matrix(train_rows, image_features), _matrix(train_rows, tabular_features)
    x_img_test, x_tab_test = _matrix(test_rows, image_features), _matrix(test_rows, tabular_features)
    y_test = _matrix(test_rows, [target]).ravel()

    img_mean, img_std = _fit_scaler(x_img_train)
    tab_mean, tab_std = _fit_scaler(x_tab_train)
    x_img_train, x_img_test = (x_img_train - img_mean) / img_std, (x_img_test - img_mean) / img_std
    x_tab_train, x_tab_test = (x_tab_train - tab_mean) / tab_std, (x_tab_test - tab_mean) / tab_std

    model = EarlyFusionModel(
        n_image=len(image_features),
        n_tabular=len(tabular_features),
        hidden=get(cfg, "fusion.hidden", 16),
        seed=get(cfg, "project.seed", 42),
    )
    predictions = model.forward(x_img_test, x_tab_test)
    again = model.forward(x_img_test, x_tab_test)
    image_only = model.forward(x_img_test, x_tab_test, tabular_mask=np.zeros(len(test_rows)))
    tabular_only = model.forward(x_img_test, x_tab_test, image_mask=np.zeros(len(test_rows)))
    late_fusion = 0.5 * image_only + 0.5 * tabular_only

    payload = {
        "approach": "early_fusion_concat_mlp",
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "image_features": image_features,
        "tabular_features": tabular_features,
        "concat_dim": len(image_features) + len(tabular_features),
        "hidden_dim": int(model.W1.shape[1]),
        "output_shape": list(predictions.shape),
        "predictions": {
            "mean": round(float(predictions.mean()), 4),
            "std": round(float(predictions.std()), 4),
            "min": round(float(predictions.min()), 4),
            "max": round(float(predictions.max()), 4),
        },
        "target_mean": round(float(y_test.mean()), 4),
        "deterministic": bool(np.allclose(predictions, again)),
        "baselines_forward": {
            "image_only_mean": round(float(image_only.mean()), 4),
            "tabular_only_mean": round(float(tabular_only.mean()), 4),
            "late_fusion_mean": round(float(late_fusion.mean()), 4),
        },
    }
    target_path = path_of(cfg, "paths.reports") / "fusion_forward.json"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info(
        "Fusion précoce : %d entraînement / %d test, dimension concaténée %d",
        payload["n_train"], payload["n_test"], payload["concat_dim"],
    )
    return payload
