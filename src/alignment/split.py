"""Découpage temporel train/validation/test (aucun mélange aléatoire)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from src.config import get, path_of
from src.errors import QualityGateError
from src.logging_utils import get_logger


def temporal_split(cfg: dict, rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Apply explicit year sets; absent configured years are reported, never synthesized.

    Each resulting partition must still contain at least one real observation.
    """
    train_years = set(get(cfg, "split.train_years", []))
    val_years = set(get(cfg, "split.val_years", []))
    test_years = set(get(cfg, "split.test_years", []))
    year_sets = {"train": train_years, "validation": val_years, "test": test_years}
    for name, years in year_sets.items():
        if not years:
            raise QualityGateError(f"Aucune année configurée pour {name}")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = year_sets[left] & year_sets[right]
        if overlap:
            raise QualityGateError(
                f"Années configurées dans plusieurs ensembles ({left}/{right}) : {sorted(overlap)}"
            )
    if not max(train_years) < min(val_years) or not max(val_years) < min(test_years):
        raise QualityGateError(
            "Les périodes doivent être strictement ordonnées : train < validation < test"
        )

    configured = train_years | val_years | test_years
    try:
        available = {int(row["Year"]) for row in rows}
    except (KeyError, TypeError, ValueError) as exc:
        raise QualityGateError(f"Année absente ou invalide dans les données du split : {exc}") from exc
    unexpected = available - configured
    if unexpected:
        raise QualityGateError(
            f"Années disponibles non affectées explicitement à un ensemble : {sorted(unexpected)}"
        )
    splits = {"train": [], "val": [], "test": []}
    for row in rows:
        year = int(row["Year"])
        if year in train_years:
            splits["train"].append(row)
        elif year in val_years:
            splits["val"].append(row)
        elif year in test_years:
            splits["test"].append(row)

    empty = [name for name, part in splits.items() if not part]
    if empty:
        raise QualityGateError(
            f"Partition(s) sans observation réelle après découpage temporel : {empty} "
            f"(années disponibles : {sorted({int(r['Year']) for r in rows})})"
        )
    return splits


def write_splits(cfg: dict, splits: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    log = get_logger()
    processed = path_of(cfg, "paths.processed")
    processed.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, rows in splits.items():
        target = processed / f"{name}.csv"
        with target.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        outputs[name] = str(target)
        log.info("Écrit %s : %d lignes", target.name, len(rows))
    return outputs
