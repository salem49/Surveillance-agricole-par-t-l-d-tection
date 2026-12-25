"""Alignement des modalités image et tabulaire sur la clé (Area, Year)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.config import get, path_of
from src.errors import QualityGateError
from src.logging_utils import get_logger

IMAGE_COLUMNS = [
    "ndvi_mean", "ndvi_median", "ndvi_p10", "ndvi_p90",
    "ndvi_std", "frac_ndvi_gt", "masked_ratio",
]


def _read_rows(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh))
    except OSError as exc:
        raise QualityGateError(f"Fichier requis pour l'alignement absent ou illisible : {path}") from exc


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def join_rows(
    tabular: list[dict[str, Any]],
    images: list[dict[str, Any]],
    require_overlap: bool = True,
    area_key: str = "Area",
    year_key: str = "Year",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Jointure pure (testable) ; lève QualityGateError si aucun recouvrement."""
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    try:
        for row in images:
            grouped[(row[area_key.lower()], int(row[year_key.lower()]))].append(row)
    except (KeyError, TypeError, ValueError) as exc:
        raise QualityGateError(f"Clé ou date image invalide pour l'alignement: {exc}") from exc

    crops_by_area_year: dict[tuple[str, int], set[str]] = defaultdict(set)
    try:
        for row in tabular:
            crops_by_area_year[(row[area_key], int(row[year_key]))].add(str(row.get("Item", "")))
    except (KeyError, TypeError, ValueError) as exc:
        raise QualityGateError(f"Clé ou date tabulaire invalide pour l'alignement: {exc}") from exc
    for key, crops in crops_by_area_year.items():
        candidates = grouped.get(key, [])
        if len(crops) > 1 and any("Item" not in image for image in candidates):
            raise QualityGateError(
                f"Caractéristiques image non spécifiques à la culture pour {key}; "
                "refus de les dupliquer entre plusieurs cultures"
            )

    merged: list[dict[str, Any]] = []
    matched_years: set[int] = set()
    for row in tabular:
        try:
            key = (row[area_key], int(row[year_key]))
        except (KeyError, TypeError, ValueError) as exc:
            raise QualityGateError(f"Clé tabulaire invalide pour l'alignement: {exc}") from exc
        candidates = grouped.get(key)
        if candidates and any("Item" in image for image in candidates):
            candidates = [image for image in candidates if image.get("Item") == row.get("Item")]
        if not candidates:
            continue
        try:
            image_features = {
                column: round(_mean([float(item[column]) for item in candidates]), 4)
                for column in IMAGE_COLUMNS
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise QualityGateError(f"Caractéristique image invalide pour la clé {key}: {exc}") from exc
        merged.append({**row, **image_features})
        matched_years.add(int(row["Year"]))

    coverage = {
        "tabular_rows": len(tabular),
        "image_scenes": len(images),
        "matched_rows": len(merged),
        "matched_years": sorted(matched_years),
        "tabular_years": sorted({int(row["Year"]) for row in tabular}),
        "image_years": sorted({int(row["year"]) for row in images}),
        "tabular_areas": sorted({str(row[area_key]) for row in tabular}),
        "image_areas": sorted({str(row[area_key.lower()]) for row in images}),
    }
    if require_overlap and not merged:
        raise QualityGateError(
            "Aucune correspondance intermodale exacte : "
            f"zones image {coverage['image_areas']} vs zones tabulaires {coverage['tabular_areas']}; "
            f"années image {coverage['image_years']} vs années tabulaires "
            f"{coverage['tabular_years'][:3]}...{coverage['tabular_years'][-3:]}."
        )
    return merged, coverage


def align_modalities(cfg: dict) -> dict[str, Any]:
    log = get_logger()
    interim = path_of(cfg, "paths.interim")
    processed = path_of(cfg, "paths.processed")
    reports = path_of(cfg, "paths.reports")
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    # Never leave a previous successful join in place when the current inputs do not align.
    target = processed / "dataset.csv"
    target.unlink(missing_ok=True)
    coverage_path = reports / "coverage.json"
    coverage_path.unlink(missing_ok=True)

    tabular_features = get(
        cfg, "fusion.tabular_features", ["rain_mm", "pesticides_t", "avg_temp"]
    )
    target_col = get(cfg, "fusion.target", "yield_hg_ha")

    tabular = _read_rows(interim / "tabular.csv")
    images = _read_rows(interim / "ndvi" / "image_features.csv")
    tabular_rows = []
    for index, row in enumerate(tabular, start=2):
        try:
            record: dict[str, Any] = {
                "Area": row["Area"],
                "Item": row["Item"],
                "Year": int(row["Year"]),
                target_col: float(row[target_col]),
            }
            for col in tabular_features:
                record[col] = float(row[col])
            tabular_rows.append(record)
        except (KeyError, TypeError, ValueError) as exc:
            raise QualityGateError(f"Ligne tabulaire invalide pour l'alignement ({index}): {exc}") from exc

    merged, coverage = join_rows(
        tabular_rows,
        images,
        require_overlap=False,
        area_key=get(cfg, "alignment.keys")[0],
        year_key=get(cfg, "alignment.keys")[1],
    )
    coverage_path.write_text(
        json.dumps(coverage, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if not merged:
        if get(cfg, "quality.require_overlap"):
            tabular_years = coverage["tabular_years"]
            raise QualityGateError(
                "Aucune correspondance intermodale exacte : "
                f"zones image {coverage['image_areas']} vs zones tabulaires "
                f"{sorted({row['Area'] for row in tabular_rows})}; "
                f"années image {coverage['image_years']} vs années tabulaires "
                f"{tabular_years[:3]}...{tabular_years[-3:]}. "
                "Collecter FAOSTAT jusqu'à l'année des images "
                "(ou des images sur la période tabulaire)."
            )
        return {"coverage": coverage, "rows": 0}

    columns = [
        "Area", "Item", "Year", target_col, *tabular_features,
        *IMAGE_COLUMNS,
    ]
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged)

    min_rows = get(cfg, "quality.min_rows_per_year", 0)
    for year in coverage["matched_years"]:
        count = sum(1 for row in merged if row["Year"] == year)
        if count < min_rows:
            raise QualityGateError(
                f"Année {year} : {count} lignes alignées (< minimum {min_rows})"
            )

    log.info(
        "Alignement : %d ligne(s), années %s",
        len(merged), coverage["matched_years"],
    )
    return {"coverage": coverage, "rows": len(merged), "output": str(target)}
