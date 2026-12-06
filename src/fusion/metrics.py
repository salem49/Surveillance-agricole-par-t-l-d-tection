"""Regression metrics for future held-out experiments (not run by the prototype)."""

from __future__ import annotations

import numpy as np


def _paired_vectors(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        actual = np.asarray(y_true, dtype=np.float64)
        predicted = np.asarray(y_pred, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Les valeurs réelles et prédites doivent être numériques : {exc}") from exc
    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Les valeurs réelles et prédites doivent être des vecteurs 1D")
    if actual.size == 0 or predicted.size == 0:
        raise ValueError("Les métriques ne sont pas définies sur des vecteurs vides")
    if actual.shape != predicted.shape:
        raise ValueError(
            f"Longueurs incompatibles : réel={actual.size}, prédit={predicted.size}"
        )
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Les métriques refusent les valeurs NaN ou infinies")
    return actual, predicted


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error, in the same units as the target."""
    actual, predicted = _paired_vectors(y_true, y_pred)
    return float(np.mean(np.abs(actual - predicted)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error, in the same units as the target."""
    actual, predicted = _paired_vectors(y_true, y_pred)
    return float(np.sqrt(np.mean(np.square(actual - predicted))))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    """Coefficient of determination; return None when the target is constant."""
    actual, predicted = _paired_vectors(y_true, y_pred)
    residual_sum = float(np.sum(np.square(actual - predicted)))
    total_sum = float(np.sum(np.square(actual - np.mean(actual))))
    if total_sum == 0.0:
        return None
    return 1.0 - residual_sum / total_sum
