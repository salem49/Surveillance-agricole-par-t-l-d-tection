"""Découpage temporel train/validation/test (aucun mélange aléatoire)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from src.config import get, path_of
from src.errors import QualityGateError
from src.logging_utils import get_logger


def temporal_split(cfg: dict, rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    val_years = set(get(cfg, "split.val_years", []))
    test_years = set(get(cfg, "split.test_years", []))
    if val_years & test_years:
        raise QualityGateError(f"Années présentes en validation et test : {sorted(val_years & test_years)}")

    splits = {"train": [], "val": [], "test": []}
    for row in rows:
        year = int(row["Year"])
        if year in test_years:
            splits["test"].append(row)
        elif year in val_years:
            splits["val"].append(row)
        else:
            splits["train"].append(row)

    empty = [name for name, part in splits.items() if not part]
    if empty:
        raise QualityGateError(
            f"Ensemble(s) vide(s) après découpage temporel : {empty} "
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
