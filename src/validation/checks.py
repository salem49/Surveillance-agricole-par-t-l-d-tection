"""Contrôles qualité : schéma, valeurs manquantes, doublons, cohérence inter-modalités."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from src.config import get, path_of
from src.errors import QualityGateError
from src.logging_utils import get_logger

TABULAR_COLUMNS = ["Area", "Item", "Year", "yield_hg_ha", "rain_mm", "pesticides_t", "avg_temp"]


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _missing_ratio(rows: list[dict[str, Any]], column: str) -> float:
    if not rows:
        return 1.0
    return sum(1 for row in rows if row.get(column) in (None, "")) / len(rows)


def check_tabular(cfg: dict) -> dict[str, Any]:
    log = get_logger()
    path = path_of(cfg, "paths.interim") / "tabular.csv"
    if not path.exists():
        raise QualityGateError(f"Table normalisée absente : {path}")
    rows = _read_rows(path)
    if not rows:
        raise QualityGateError("La table tabulaire normalisée est vide")

    header = list(rows[0].keys())
    missing_columns = [column for column in TABULAR_COLUMNS if column not in header]
    if missing_columns:
        raise QualityGateError(f"Colonnes manquantes : {missing_columns}")

    duplicate_keys = len(rows) - len({(r["Area"], r["Item"], r["Year"]) for r in rows})
    if duplicate_keys:
        raise QualityGateError(
            f"{duplicate_keys} doublon(s) sur la clé (Area, Item, Year)"
        )

    limit = get(cfg, "quality.max_missing_ratio")
    missing = {
        column: round(_missing_ratio(rows, column), 4)
        for column in ("rain_mm", "pesticides_t", "avg_temp")
    }
    too_missing = {column: ratio for column, ratio in missing.items() if ratio > limit}
    if too_missing:
        raise QualityGateError(
            f"Taux de valeurs manquantes au-dessus de {limit:.0%} : {too_missing}"
        )

    log.info("Table tabulaire valide : %d lignes", len(rows))
    return {"rows": len(rows), "duplicates": duplicate_keys, "missing_ratio": missing}


def check_images(cfg: dict) -> dict[str, Any]:
    log = get_logger()
    raw = path_of(cfg, "paths.raw_images")
    bands = get(cfg, "stac.bands")
    scenes = sorted({p.name.rsplit("_", 1)[0] for p in raw.glob("*_B04.tif")})
    if not scenes:
        raise QualityGateError(f"Aucune scène B04 dans {raw}")

    checked = []
    for scene in scenes:
        paths = {band: raw / f"{scene}_{band}.tif" for band in bands}
        for band, band_path in paths.items():
            if not band_path.exists() or band_path.stat().st_size == 0:
                raise QualityGateError(f"Bande absente ou vide : {band_path.name}")

        with rasterio.open(paths["B04"]) as red, rasterio.open(paths["B08"]) as nir:
            if red.crs is None or nir.crs is None:
                raise QualityGateError(f"Projection absente pour {scene}")
            if (red.height, red.width) != (nir.height, nir.width):
                raise QualityGateError(f"Dimensions B04/B08 incohérentes pour {scene}")
            if red.dtypes[0] != "uint16" or nir.dtypes[0] != "uint16":
                raise QualityGateError(f"Type attendu uint16 pour {scene}")
            checked.append(
                {
                    "scene": scene,
                    "shape": [red.height, red.width],
                    "crs": str(red.crs),
                }
            )
    log.info("Images valides : %d scène(s)", len(checked))
    return {"scenes": checked}


def check_ndvi(cfg: dict) -> dict[str, Any]:
    log = get_logger()
    ndvi_dir = path_of(cfg, "paths.interim") / "ndvi"
    stats_files = sorted(ndvi_dir.glob("*_stats.json"))
    if not stats_files:
        raise QualityGateError(f"Aucune statistique NDVI dans {ndvi_dir}")

    low, high = get(cfg, "quality.ndvi_mean_range")
    max_masked = get(cfg, "quality.max_masked_ratio")
    scenes = []
    for stats_file in stats_files:
        stats = json.loads(stats_file.read_text(encoding="utf-8"))
        mean = stats["ndvi_mean"]
        if not (low <= mean <= high):
            raise QualityGateError(
                f"NDVI moyen hors plage [{low}, {high}] pour {stats['scene']} : {mean}"
            )
        if stats["masked_ratio"] > max_masked:
            raise QualityGateError(
                f"Trop de pixels masqués ({stats['masked_ratio']:.0%}) pour {stats['scene']}"
            )
        scenes.append(stats)
    log.info("Contrôle NDVI valide pour %d scène(s)", len(scenes))
    return {"scenes": scenes}


def check_intermodal(cfg: dict) -> dict[str, Any]:
    """Chaque ligne du jeu fusionné doit porter ses deux modalités et une clé valide."""
    log = get_logger()
    dataset = path_of(cfg, "paths.processed") / "dataset.csv"
    if not dataset.exists():
        raise QualityGateError(f"Jeu fusionné absent : {dataset}")

    rows = _read_rows(dataset)
    if not rows:
        raise QualityGateError("Le jeu fusionné est vide : aucune correspondance inter-modalités")

    image_features = get(cfg, "fusion.image_features")
    tabular_features = get(cfg, "fusion.tabular_features")
    for column in ["Area", "Item", "Year", *image_features, *tabular_features]:
        if column not in rows[0]:
            raise QualityGateError(f"Colonne absente du jeu fusionné : {column}")

    for row in rows:
        for column in image_features + tabular_features:
            try:
                value = float(row[column])
            except (TypeError, ValueError):
                raise QualityGateError(
                    f"Valeur non numérique ({column}) pour {row['Area']}-{row['Item']}-{row['Year']}"
                ) from None
            if not np.isfinite(value):
                raise QualityGateError(
                    f"Modalité manquante ({column}) pour {row['Area']}-{row['Item']}-{row['Year']}"
                )

    missing_ndvi = [row for row in rows if float(row["ndvi_mean"]) < -1]
    if missing_ndvi:
        raise QualityGateError(f"{len(missing_ndvi)} ligne(s) sans NDVI valide")

    log.info("Cohérence inter-modalités validée : %d échantillons", len(rows))
    return {"rows": len(rows), "columns": len(rows[0])}


def check_split(cfg: dict, splits: dict[str, list[dict[str, str]]]) -> dict[str, Any]:
    """Aucune fuite : une clé (Area, Item, Year) ne doit appartenir qu'à un seul ensemble."""
    seen: dict[tuple, str] = {}
    for name, rows in splits.items():
        for row in rows:
            key = (row["Area"], row["Item"], row["Year"])
            if key in seen:
                raise QualityGateError(
                    f"Fuite train/test : {key} présent dans {seen[key]} et {name}"
                )
            seen[key] = name
    years = {
        name: sorted({int(row["Year"]) for row in rows}) for name, rows in splits.items()
    }
    overlaps = set(years["train"]) & set(years["test"])
    if overlaps:
        raise QualityGateError(f"Années partagées entre train et test : {sorted(overlaps)}")
    return {"sizes": {name: len(rows) for name, rows in splits.items()}, "years": years}


def quality_report(cfg: dict) -> dict[str, Any]:
    return {
        "tabular": check_tabular(cfg),
        "images": check_images(cfg),
        "ndvi": check_ndvi(cfg),
    }
