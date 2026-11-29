"""Calcul du NDVI masqué par SCL, par bandes (faible empreinte mémoire) + statistiques."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds, transform as window_transform

from src.config import get, path_of
from src.errors import QualityGateError
from src.logging_utils import get_logger

STEM_RE = re.compile(r"_(\d{8})T")
STRIP_ROWS = 1024
HIST_BINS = 1000


def _scl_on_grid(scl_src: rasterio.DatasetReader, red: rasterio.DatasetReader) -> np.ndarray:
    scl = scl_src.read(1)
    target = (red.height, red.width)
    if scl.shape == target:
        return scl
    factor_y = target[0] / scl.shape[0]
    factor_x = target[1] / scl.shape[1]
    if float(factor_y).is_integer() and float(factor_x).is_integer():
        upsampled = np.repeat(np.repeat(scl, int(factor_y), axis=0), int(factor_x), axis=1)
        return upsampled[: target[0], : target[1]]
    resampled = np.zeros(target, dtype="uint8")
    reproject(
        scl, resampled,
        src_transform=scl_src.transform, src_crs=scl_src.crs,
        dst_transform=red.transform, dst_crs=red.crs,
        resampling=Resampling.nearest,
    )
    return resampled


def _percentile(counts: np.ndarray, edges: np.ndarray, q: float) -> float | None:
    total = counts.sum()
    if total == 0:
        return None
    cdf = np.cumsum(counts) / total
    return float(edges[min(int(np.searchsorted(cdf, q)), len(edges) - 1)])


def compute_scene(prefix: str, cfg: dict) -> dict[str, Any]:
    log = get_logger()
    raw = path_of(cfg, "paths.raw_images")
    out_dir = path_of(cfg, "paths.interim") / "ndvi"
    out_dir.mkdir(parents=True, exist_ok=True)

    ndvi_path = out_dir / f"{prefix}_NDVI.tif"
    stats_path = out_dir / f"{prefix}_stats.json"
    if ndvi_path.exists() and stats_path.exists():
        log.info("%s : NDVI déjà calculé, ignoré", prefix)
        return json.loads(stats_path.read_text(encoding="utf-8"))

    offset = get(cfg, "preprocessing.boa_offset")
    bad_classes = np.array(get(cfg, "preprocessing.scl_bad"), dtype="uint8")
    excluded_classes = np.array(get(cfg, "preprocessing.scl_excluded", []), dtype="uint8")
    threshold = get(cfg, "preprocessing.ndvi_gt")
    grid_rows, grid_cols = get(cfg, "preprocessing.grid", [4, 4])
    region = get(cfg, "alignment.image_region")

    match = STEM_RE.search(prefix)
    if not match:
        raise QualityGateError(f"Date illisible dans le nom de scène : {prefix}")
    year = int(match.group(1)[:4])

    with rasterio.open(raw / f"{prefix}_B04.tif") as red_src, \
         rasterio.open(raw / f"{prefix}_B08.tif") as nir_src, \
         rasterio.open(raw / f"{prefix}_SCL.tif") as scl_src:

        height, width = red_src.height, red_src.width
        col_off = row_off = 0
        if get(cfg, "preprocessing.roi", True):
            west, south, east, north = transform_bounds(
                "EPSG:4326", red_src.crs, *get(cfg, "stac.bbox")
            )
            win = from_bounds(west, south, east, north, transform=red_src.transform)
            win = win.round_offsets().round_lengths()
            col_off = max(0, int(win.col_off))
            row_off = max(0, int(win.row_off))
            width = min(int(win.width), red_src.width - col_off)
            height = min(int(win.height), red_src.height - row_off)
            if width <= 0 or height <= 0:
                raise QualityGateError(f"Emprise bbox hors de la scène {prefix}")

        scl = _scl_on_grid(scl_src, red_src)
        total_pixels = height * width
        out_window = Window(col_off, row_off, width, height)

        profile = red_src.profile.copy()
        profile.update(
            dtype="float32", count=1, nodata=float("nan"),
            compress="deflate", tiled=True, blockxsize=512, blockysize=512,
            height=height, width=width,
            transform=window_transform(out_window, red_src.transform),
        )

        hist_counts = np.zeros(HIST_BINS)
        edges = np.linspace(-1.0, 1.0, HIST_BINS + 1)
        cell_sum = np.zeros(grid_rows * grid_cols)
        cell_count = np.zeros(grid_rows * grid_cols)
        total_sum = total_sq = 0.0
        n_valid = n_gt = n_cloud = n_excluded = 0
        vmin, vmax = np.inf, -np.inf

        row_cells = np.minimum(np.arange(height) * grid_rows // height, grid_rows - 1)
        col_cells = np.minimum(np.arange(width) * grid_cols // width, grid_cols - 1)

        with rasterio.open(ndvi_path, "w", **profile) as dst:
            for row0 in range(0, height, STRIP_ROWS):
                rows = min(STRIP_ROWS, height - row0)
                window = Window(col_off, row_off + row0, width, rows)
                red_dn = red_src.read(1, window=window)
                nir_dn = nir_src.read(1, window=window)
                scl_strip = scl[
                    row_off + row0: row_off + row0 + rows, col_off: col_off + width
                ]

                cloud_invalid = (
                    (red_dn <= 0) | (nir_dn <= 0) | np.isin(scl_strip, bad_classes)
                )
                excluded = np.isin(scl_strip, excluded_classes)
                valid = ~cloud_invalid & ~excluded
                n_cloud += int(cloud_invalid.sum())
                n_excluded += int(excluded.sum())
                red = red_dn.astype("float32")
                nir = nir_dn.astype("float32")
                red -= offset
                nir -= offset
                denom = red + nir

                ndvi = np.full((rows, width), np.nan, dtype="float32")
                np.divide(nir - red, denom, out=ndvi, where=valid & (np.abs(denom) > 1e-6))
                np.clip(ndvi, -1.0, 1.0, out=ndvi)
                dst.write(ndvi, 1, window=Window(0, row0, width, rows))

                values = ndvi[np.isfinite(ndvi)]
                if values.size:
                    total_sum += float(values.sum(dtype="float64"))
                    total_sq += float(np.square(values, dtype="float64").sum())
                    n_valid += values.size
                    n_gt += int((values > threshold).sum())
                    vmin = min(vmin, float(values.min()))
                    vmax = max(vmax, float(values.max()))
                    hist_counts += np.histogram(values, bins=edges)[0]
                    flat_ids = (
                        row_cells[row0: row0 + rows, None] * grid_cols
                        + col_cells[None, :]
                    ).ravel()
                    mask = np.isfinite(ndvi).ravel()
                    weights = ndvi.ravel()[mask]
                    cell_sum += np.bincount(
                        flat_ids[mask], weights=weights, minlength=grid_rows * grid_cols
                    )
                    cell_count += np.bincount(
                        flat_ids[mask], minlength=grid_rows * grid_cols
                    )
                log.info("%s : lignes %d-%d traitées", prefix, row0, row0 + rows)

    if n_valid == 0:
        raise QualityGateError(f"Aucun pixel NDVI valide pour {prefix}")

    mean = total_sum / n_valid
    variance = max(total_sq / n_valid - mean**2, 0.0)
    stats = {
        "scene": prefix,
        "area": region,
        "year": year,
        "ndvi_mean": round(mean, 4),
        "ndvi_median": round(_percentile(hist_counts, edges, 0.5), 4),
        "ndvi_p10": round(_percentile(hist_counts, edges, 0.1), 4),
        "ndvi_p90": round(_percentile(hist_counts, edges, 0.9), 4),
        "ndvi_std": round(float(np.sqrt(variance)), 4),
        "ndvi_min": round(vmin, 4),
        "ndvi_max": round(vmax, 4),
        "frac_ndvi_gt": round(n_gt / n_valid, 4),
        "masked_ratio": round(n_cloud / total_pixels, 4),
        "excluded_ratio": round(n_excluded / total_pixels, 4),
        "valid_pixels": int(n_valid),
        "grid": [
            round(float(cell_sum[i] / cell_count[i]), 4) if cell_count[i] else None
            for i in range(grid_rows * grid_cols)
        ],
        "grid_shape": [grid_rows, grid_cols],
        "ndvi_file": str(ndvi_path),
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info(
        "%s : NDVI moyen %.3f, masqué %.1f%%", prefix, stats["ndvi_mean"], 100 * stats["masked_ratio"]
    )
    return stats


def _write_features_csv(cfg: dict) -> Path:
    ndvi_dir = path_of(cfg, "paths.interim") / "ndvi"
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(ndvi_dir.glob("*_stats.json"))
    ]
    target = ndvi_dir / "image_features.csv"
    columns = [
        "area", "year", "scene", "ndvi_mean", "ndvi_median", "ndvi_p10", "ndvi_p90",
        "ndvi_std", "frac_ndvi_gt", "masked_ratio", "valid_pixels",
    ]
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    return target


def preprocess_images(cfg: dict) -> dict[str, Any]:
    raw = path_of(cfg, "paths.raw_images")
    prefixes = sorted({p.name.rsplit("_", 1)[0] for p in raw.glob("*_B04.tif")})
    if not prefixes:
        raise QualityGateError(f"Aucune scène à prétraiter dans {raw}")

    scenes = [compute_scene(prefix, cfg) for prefix in prefixes]
    features = _write_features_csv(cfg)
    return {
        "scenes": len(scenes),
        "year_min": min(scene["year"] for scene in scenes),
        "year_max": max(scene["year"] for scene in scenes),
        "ndvi_mean_min": min(scene["ndvi_mean"] for scene in scenes),
        "ndvi_mean_max": max(scene["ndvi_mean"] for scene in scenes),
        "masked_ratio_max": max(scene["masked_ratio"] for scene in scenes),
        "excluded_ratio_max": max(scene["excluded_ratio"] for scene in scenes),
        "features_file": str(features),
    }
