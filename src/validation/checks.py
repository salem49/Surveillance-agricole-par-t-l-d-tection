"""Contrôles qualité : schéma, valeurs manquantes, doublons, cohérence inter-modalités."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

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

    numeric_columns = ("yield_hg_ha", "rain_mm", "pesticides_t", "avg_temp")
    missing_exact = {column: _missing_ratio(rows, column) for column in numeric_columns}
    limit = get(cfg, "quality.max_missing_ratio")
    too_missing = {column: ratio for column, ratio in missing_exact.items() if ratio > limit}
    if too_missing:
        raise QualityGateError(
            f"Taux de valeurs manquantes au-dessus de {limit:.0%} : {too_missing}"
        )
    missing = {column: round(ratio, 4) for column, ratio in missing_exact.items()}

    numeric_min: dict[str, float] = {column: math.inf for column in numeric_columns}
    numeric_max: dict[str, float] = {column: -math.inf for column in numeric_columns}
    for index, row in enumerate(rows, start=2):
        if any(not str(row.get(key, "")).strip() for key in ("Area", "Item", "Year")):
            raise QualityGateError(f"Clé tabulaire vide à la ligne {index}")
        try:
            year = int(row["Year"])
        except (TypeError, ValueError):
            raise QualityGateError(f"Année tabulaire invalide à la ligne {index}: {row['Year']!r}") from None
        if str(year) != str(row["Year"]).strip():
            raise QualityGateError(f"Année tabulaire non entière à la ligne {index}: {row['Year']!r}")
        if not get(cfg, "tabular.year_min") <= year <= get(cfg, "tabular.year_max"):
            raise QualityGateError(f"Année tabulaire hors période configurée à la ligne {index}: {year}")
        for column in numeric_columns:
            raw_value = row.get(column)
            if raw_value in (None, ""):
                if column == "yield_hg_ha":
                    raise QualityGateError(f"Cible manquante à la ligne {index}")
                continue
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                raise QualityGateError(f"Valeur non numérique ({column}) à la ligne {index}: {raw_value!r}") from None
            if not math.isfinite(value):
                raise QualityGateError(f"Valeur non finie ({column}) à la ligne {index}: {raw_value!r}")
            if column in ("yield_hg_ha", "rain_mm", "pesticides_t") and value < 0:
                raise QualityGateError(f"Valeur négative impossible ({column}) à la ligne {index}: {value}")
            numeric_min[column] = min(numeric_min[column], value)
            numeric_max[column] = max(numeric_max[column], value)

    log.info("Table tabulaire valide : %d lignes", len(rows))
    return {
        "rows": len(rows), "duplicates": duplicate_keys,
        "missing_ratio": missing,
        "numeric_min": {k: v for k, v in numeric_min.items() if math.isfinite(v)},
        "numeric_max": {k: v for k, v in numeric_max.items() if math.isfinite(v)},
    }


def check_images(cfg: dict) -> dict[str, Any]:
    try:
        import rasterio
    except ImportError as exc:
        raise QualityGateError("Dépendance rasterio requise pour valider les images") from exc
    log = get_logger()
    raw = path_of(cfg, "paths.raw_images")
    bands = get(cfg, "stac.bands")
    if not isinstance(bands, list) or not {"B04", "B08", "SCL"}.issubset(bands):
        raise QualityGateError("Configuration des bandes incompatible avec les contrôles Sentinel-2")
    band_stems = {
        band: {p.name[: -len(f"_{band}.tif")] for p in raw.glob(f"*_{band}.tif")}
        for band in bands
    }
    scenes = sorted(band_stems["B04"])
    if not scenes:
        raise QualityGateError(f"Aucune scène B04 dans {raw}")
    for band, stems in band_stems.items():
        if stems != set(scenes):
            raise QualityGateError(
                f"Scènes Sentinel-2 incompatibles pour {band} : "
                f"absentes={sorted(set(scenes) - stems)}, orphelines={sorted(stems - set(scenes))}"
            )

    checked = []
    for scene in scenes:
        paths = {band: raw / f"{scene}_{band}.tif" for band in bands}
        for band, band_path in paths.items():
            if not band_path.exists() or band_path.stat().st_size == 0:
                raise QualityGateError(f"Bande absente ou vide : {band_path.name}")

        with (rasterio.open(paths["B04"]) as red,
              rasterio.open(paths["B08"]) as nir,
              rasterio.open(paths["SCL"]) as scl):
            if red.crs is None or nir.crs is None or scl.crs is None:
                raise QualityGateError(f"Projection absente pour {scene}")
            if red.crs != nir.crs or red.crs != scl.crs:
                raise QualityGateError(f"CRS B04/B08/SCL incohérents pour {scene}")
            if ((red.height, red.width) != (nir.height, nir.width)
                    or red.transform != nir.transform):
                raise QualityGateError(f"Dimensions ou grille B04/B08 incohérentes pour {scene}")
            if red.dtypes[0] != "uint16" or nir.dtypes[0] != "uint16":
                raise QualityGateError(f"Type attendu uint16 pour {scene}")
            if scl.dtypes[0] != "uint8":
                raise QualityGateError(f"Type attendu uint8 pour SCL ({scene})")
            tolerance = max(abs(red.transform.a), abs(red.transform.e), abs(scl.transform.a), abs(scl.transform.e)) * 2
            if any(abs(a - b) > tolerance for a, b in zip(red.bounds, scl.bounds)):
                raise QualityGateError(f"Emprise géométrique SCL/B04 incohérente pour {scene}")
            try:
                red.read(1, window=((0, 1), (0, 1)))
                nir.read(1, window=((0, 1), (0, 1)))
                scl.read(1, window=((0, 1), (0, 1)))
            except (rasterio.errors.RasterioError, ValueError) as exc:
                raise QualityGateError(f"Raster illisible pour {scene}: {exc}") from exc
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
    try:
        import rasterio
    except ImportError as exc:
        raise QualityGateError("Dépendance rasterio requise pour valider le NDVI") from exc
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
        required = ("ndvi_mean", "ndvi_min", "ndvi_max", "masked_ratio", "excluded_ratio", "valid_pixels")
        if any(key not in stats for key in required):
            raise QualityGateError(f"Statistiques NDVI incomplètes : {stats_file.name}")
        for key in required[:-1]:
            if not isinstance(stats[key], (int, float)) or isinstance(stats[key], bool) or not math.isfinite(stats[key]):
                raise QualityGateError(f"Statistique NDVI non finie ({key}) : {stats_file.name}")
        mean = stats["ndvi_mean"]
        if not (low <= mean <= high):
            raise QualityGateError(
                f"NDVI moyen hors plage [{low}, {high}] pour {stats['scene']} : {mean}"
            )
        if stats["masked_ratio"] > max_masked:
            raise QualityGateError(
                f"Trop de pixels masqués ({stats['masked_ratio']:.0%}) pour {stats['scene']}"
            )
        if not -1 <= stats["ndvi_min"] <= stats["ndvi_max"] <= 1:
            raise QualityGateError(f"Plage NDVI hors [-1, 1] pour {stats['scene']}")
        if any(not 0 <= stats[key] <= 1 for key in ("masked_ratio", "excluded_ratio")):
            raise QualityGateError(f"Ratio NDVI hors [0, 1] pour {stats['scene']}")
        if not isinstance(stats["valid_pixels"], int) or stats["valid_pixels"] <= 0:
            raise QualityGateError(f"Nombre de pixels valides incorrect pour {stats['scene']}")
        ndvi_path = Path(stats.get("ndvi_file", ""))
        if not ndvi_path.is_file():
            raise QualityGateError(f"Raster NDVI absent : {ndvi_path}")
        try:
            with rasterio.open(ndvi_path) as raster:
                if raster.count != 1 or raster.dtypes[0] != "float32" or raster.crs is None:
                    raise QualityGateError(f"Schéma du raster NDVI invalide : {ndvi_path.name}")
                actual_min, actual_max, finite_count = math.inf, -math.inf, 0
                for _, window in raster.block_windows(1):
                    values = raster.read(1, window=window)
                    if np.isinf(values).any():
                        raise QualityGateError(f"Valeur infinie dans le raster NDVI : {ndvi_path.name}")
                    valid_values = values[np.isfinite(values)]
                    if valid_values.size:
                        actual_min = min(actual_min, float(valid_values.min()))
                        actual_max = max(actual_max, float(valid_values.max()))
                        finite_count += int(valid_values.size)
                if (not finite_count or finite_count != stats["valid_pixels"]
                        or actual_min < -1 or actual_max > 1
                        or not math.isclose(actual_min, stats["ndvi_min"], abs_tol=1e-3)
                        or not math.isclose(actual_max, stats["ndvi_max"], abs_tol=1e-3)):
                    raise QualityGateError(f"Pixels NDVI invalides ou hors [-1, 1] : {ndvi_path.name}")
        except rasterio.errors.RasterioError as exc:
            raise QualityGateError(f"Raster NDVI illisible ({ndvi_path.name}) : {exc}") from exc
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
    target = get(cfg, "fusion.target")
    for column in ["Area", "Item", "Year", target, *image_features, *tabular_features]:
        if column not in rows[0]:
            raise QualityGateError(f"Colonne absente du jeu fusionné : {column}")

    seen: set[tuple[str, str, str]] = set()
    for index, row in enumerate(rows, start=2):
        if any(not row.get(key, "").strip() for key in ("Area", "Item", "Year")):
            raise QualityGateError(f"Clé intermodale vide à la ligne {index}")
        key = (row["Area"], row["Item"], row["Year"])
        if key in seen:
            raise QualityGateError(f"Doublon intermodal sur (Area, Item, Year) : {key}")
        seen.add(key)
        if row["Area"] != get(cfg, "alignment.image_region"):
            raise QualityGateError(
                f"Zone cible incohérente ({row['Area']!r}) : "
                f"les caractéristiques image sont étiquetées {get(cfg, 'alignment.image_region')!r}"
            )
        try:
            year = int(row["Year"])
        except ValueError:
            raise QualityGateError(f"Année intermodale invalide à la ligne {index}") from None
        if not get(cfg, "tabular.year_min") <= year <= get(cfg, "tabular.year_max"):
            raise QualityGateError(f"Année intermodale hors période configurée : {year}")
        for column in [target, *image_features, *tabular_features]:
            try:
                value = float(row[column])
            except (TypeError, ValueError):
                raise QualityGateError(
                    f"Valeur non numérique ({column}) pour {row['Area']}-{row['Item']}-{row['Year']}"
                ) from None
            if not np.isfinite(value):
                raise QualityGateError(
                    f"Valeur non finie ({column}) pour {row['Area']}-{row['Item']}-{row['Year']}"
                )
            if column == target and value < 0:
                raise QualityGateError(f"Cible de rendement négative à la ligne {index}")

    missing_ndvi = [row for row in rows if float(row["ndvi_mean"]) < -1]
    if missing_ndvi:
        raise QualityGateError(f"{len(missing_ndvi)} ligne(s) sans NDVI valide")

    log.info("Cohérence inter-modalités validée : %d échantillons", len(rows))
    return {"rows": len(rows), "columns": len(rows[0])}


def check_split(cfg: dict, splits: dict[str, list[dict[str, str]]]) -> dict[str, Any]:
    """Validate unique observations, explicit year membership and temporal separation."""
    partition_names = ("train", "val", "test")
    empty = [name for name in partition_names if not splits.get(name)]
    if empty:
        raise QualityGateError(f"Partition(s) sans observation réelle : {empty}")

    configured_by_partition = {
        "train": get(cfg, "split.train_years"),
        "val": get(cfg, "split.val_years"),
        "test": get(cfg, "split.test_years"),
    }
    has_year_config = all(isinstance(years, list) for years in configured_by_partition.values())
    if has_year_config:
        configured_by_partition = {
            name: set(years) for name, years in configured_by_partition.items()
        }
        configured_all = set().union(*configured_by_partition.values())
    else:
        configured_all = set()

    seen: dict[tuple, str] = {}
    for name, rows in splits.items():
        for row in rows:
            key = (row["Area"], row["Item"], row["Year"])
            if key in seen:
                previous = seen[key]
                if previous == name:
                    raise QualityGateError(f"Clé dupliquée dans l'ensemble {name} : {key}")
                raise QualityGateError(
                    f"Observation présente dans plusieurs partitions ({previous}, {name}) : {key}"
                )
            seen[key] = name
            try:
                year = int(row["Year"])
            except (KeyError, TypeError, ValueError) as exc:
                raise QualityGateError(f"Année absente ou invalide dans {name} : {exc}") from exc
            if has_year_config and year not in configured_by_partition[name]:
                if year not in configured_all:
                    raise QualityGateError(f"Année présente mais non configurée : {year} (partition {name})")
                assigned = sorted(
                    target for target, years in configured_by_partition.items() if year in years
                )
                raise QualityGateError(
                    f"Année {year} affectée à {name} mais configurée pour {assigned}"
                )
    years = {
        name: sorted({int(row["Year"]) for row in rows}) for name, rows in splits.items()
    }
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlaps = set(years[left]) & set(years[right])
        if overlaps:
            raise QualityGateError(f"Années partagées entre {left} et {right} : {sorted(overlaps)}")
    if (years["train"] and years["val"] and years["test"]
            and not (max(years["train"]) < min(years["val"])
                     and max(years["val"]) < min(years["test"]))):
        raise QualityGateError("Les années présentes doivent respecter train < validation < test")
    missing_years = {
        name: sorted(set(configured_by_partition[name]) - set(years[name]))
        for name in partition_names
    } if has_year_config else {name: [] for name in partition_names}
    return {
        "sizes": {name: len(rows) for name, rows in splits.items()},
        "years": years,
        "missing_configured_years": missing_years,
    }


def quality_report(cfg: dict) -> dict[str, Any]:
    return {
        "tabular": check_tabular(cfg),
        "images": check_images(cfg),
        "ndvi": check_ndvi(cfg),
    }
