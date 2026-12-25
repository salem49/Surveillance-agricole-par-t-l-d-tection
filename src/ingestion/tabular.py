"""Normalisation des CSV tabulaires (FAOSTAT / Banque mondiale) en une table unique."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import get, path_of
from src.errors import QualityGateError
from src.logging_utils import get_logger


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        reader.fieldnames = [name.strip() for name in reader.fieldnames or []]
        return [
            {key.strip(): (value or "").strip() for key, value in row.items()}
            for row in reader
        ]


def _to_float(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _ingest_owid_nasa_power(cfg: dict) -> dict[str, Any]:
    log = get_logger()
    raw = path_of(cfg, "paths.raw_tabular")
    interim = path_of(cfg, "paths.interim")
    interim.mkdir(parents=True, exist_ok=True)

    required_files = ("wheat_yields.csv", "nasa_power.csv")
    missing_files = [name for name in required_files if not (raw / name).is_file()]
    if missing_files:
        raise QualityGateError(f"Fichiers tabulaires sources absents dans {raw}: {missing_files}")

    yields = _read_csv(raw / "wheat_yields.csv")
    weather = _read_csv(raw / "nasa_power.csv")
    weather_by_key = {(row["Area"], row["Year"]): row for row in weather}

    tabular_features = get(
        cfg, "fusion.tabular_features", ["rain_mm", "avg_temp", "soil_wetness", "solar_rad"]
    )
    year_min = get(cfg, "tabular.year_min")
    year_max = get(cfg, "tabular.year_max")
    crop = get(cfg, "tabular.crop", "Wheat")
    regions = get(cfg, "regions")
    allowed_areas = set(regions.keys()) if isinstance(regions, dict) else None
    drop_incomplete = get(cfg, "tabular.drop_incomplete", False)

    rows: list[dict[str, Any]] = []
    dropped_incomplete = 0
    for row in yields:
        area = row.get("Area", "")
        item = row.get("Item", "")
        if allowed_areas is not None and area not in allowed_areas:
            continue
        if crop and item != crop:
            continue
        try:
            year = int(row["Year"])
        except (KeyError, TypeError, ValueError):
            continue
        if year_min is not None and year < year_min:
            continue
        if year_max is not None and year > year_max:
            continue
        value = _to_float(row.get("Value", ""))
        if value is None:
            continue
        wrow = weather_by_key.get((area, str(year)), {})
        record: dict[str, Any] = {
            "Area": area,
            "Item": item,
            "Year": year,
            "yield_hg_ha": value,
        }
        for col in tabular_features:
            record[col] = _to_float(wrow.get(col, ""))
        if drop_incomplete and any(record[col] is None for col in tabular_features):
            dropped_incomplete += 1
            continue
        rows.append(record)

    if not rows:
        raise QualityGateError(
            "Aucune ligne tabulaire après filtrage : vérifier regions, tabular.crop et year_min/year_max"
        )

    keys = [(row["Area"], row["Item"], row["Year"]) for row in rows]
    duplicates = sum(count - 1 for count in Counter(keys).values() if count > 1)
    if duplicates:
        log.warning("%d doublon(s) (Area, Item, Year) détecté(s)", duplicates)

    total = len(rows)
    missing = {
        col: sum(1 for row in rows if row[col] is None) for col in tabular_features
    }
    missing_ratio = {col: round(n / total, 4) if total else 0.0 for col, n in missing.items()}

    target = interim / "tabular.csv"
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    years = sorted({row["Year"] for row in rows})
    stats = {
        "rows": total,
        "countries": len({row["Area"] for row in rows}),
        "items": len({row["Item"] for row in rows}),
        "year_min": years[0] if years else None,
        "year_max": years[-1] if years else None,
        "duplicates": duplicates,
        "missing_ratio": missing_ratio,
        "dropped_incomplete": dropped_incomplete,
        "year_filter": [year_min, year_max],
        "output": str(target),
    }
    log.info(
        "Table normalisée (OWID + NASA POWER) : %d lignes, %d zones, années %s-%s",
        total, stats["countries"], stats["year_min"], stats["year_max"],
    )
    return stats


def ingest_tabular(cfg: dict) -> dict[str, Any]:
    if get(cfg, "tabular.source", "legacy") == "owid_nasa_power":
        return _ingest_owid_nasa_power(cfg)

    log = get_logger()
    raw = path_of(cfg, "paths.raw_tabular")
    interim = path_of(cfg, "paths.interim")
    interim.mkdir(parents=True, exist_ok=True)

    required_files = ("yield.csv", "rainfall.csv", "temp.csv", "pesticides.csv")
    missing_files = [name for name in required_files if not (raw / name).is_file()]
    if missing_files:
        raise QualityGateError(f"Fichiers tabulaires sources absents dans {raw}: {missing_files}")

    yields = _read_csv(raw / "yield.csv")
    rains = _read_csv(raw / "rainfall.csv")
    temps = _read_csv(raw / "temp.csv")
    pesticides = _read_csv(raw / "pesticides.csv")

    rain_by_key = {
        (row["Area"], row["Year"]): _to_float(row["average_rain_fall_mm_per_year"])
        for row in rains
    }
    temp_by_key = {
        (row["country"], row["year"]): _to_float(row["avg_temp"]) for row in temps
    }
    pest_by_key = {
        (row["Area"], row["Year"]): _to_float(row["Value"])
        for row in pesticides
        if row.get("Item") == "Pesticides (total)" and row.get("Element") == "Use"
    }

    rows: list[dict[str, Any]] = []
    year_min = get(cfg, "tabular.year_min")
    year_max = get(cfg, "tabular.year_max")
    drop_incomplete = get(cfg, "tabular.drop_incomplete", False)
    dropped_incomplete = 0
    for row in yields:
        if row.get("Element") != "Yield":
            continue
        year = int(row["Year"])
        if year_min is not None and year < year_min:
            continue
        if year_max is not None and year > year_max:
            continue
        value = _to_float(row.get("Value", ""))
        if value is None:
            continue
        key = (row["Area"], row["Year"])
        record = {
            "Area": row["Area"],
            "Item": row["Item"],
            "Year": year,
            "yield_hg_ha": value,
            "rain_mm": rain_by_key.get(key),
            "pesticides_t": pest_by_key.get(key),
            "avg_temp": temp_by_key.get(key),
        }
        if drop_incomplete and any(
            record[column] is None
            for column in ("rain_mm", "pesticides_t", "avg_temp")
        ):
            dropped_incomplete += 1
            continue
        rows.append(record)

    if not rows:
        raise QualityGateError(
            "Aucune ligne tabulaire après filtrage : vérifier tabular.year_min/year_max"
        )

    keys = [(row["Area"], row["Item"], row["Year"]) for row in rows]
    duplicates = sum(count - 1 for count in Counter(keys).values() if count > 1)
    if duplicates:
        log.warning("%d doublon(s) (Area, Item, Year) détecté(s)", duplicates)

    total = len(rows)
    missing = {
        col: sum(1 for row in rows if row[col] is None)
        for col in ("rain_mm", "pesticides_t", "avg_temp")
    }
    missing_ratio = {col: round(n / total, 4) if total else 0.0 for col, n in missing.items()}

    target = interim / "tabular.csv"
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    years = sorted({row["Year"] for row in rows})
    stats = {
        "rows": total,
        "countries": len({row["Area"] for row in rows}),
        "items": len({row["Item"] for row in rows}),
        "year_min": years[0] if years else None,
        "year_max": years[-1] if years else None,
        "duplicates": duplicates,
        "missing_ratio": missing_ratio,
        "dropped_incomplete": dropped_incomplete,
        "year_filter": [year_min, year_max],
        "output": str(target),
    }
    log.info(
        "Table normalisée : %d lignes, %d pays, années %s-%s",
        total, stats["countries"], stats["year_min"], stats["year_max"],
    )
    return stats
