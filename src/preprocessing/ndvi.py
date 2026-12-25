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

STEM_RE = re.compile(r"_(\d{8})(?:T|_)")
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


def _record_invalid_scene(
    prefix: str,
    ndvi_path: Path,
    stats_path: Path,
    profile: dict,
    *,
    reason: str,
    region: str | None,
    year: int,
    cfg: dict,
    n_cloud: int,
    n_excluded: int,
    total_pixels: int,
    n_valid: int,
) -> dict[str, Any]:
    log = get_logger()
    if not ndvi_path.exists():
        with rasterio.open(ndvi_path, "w", **profile) as dst:
            dst.write(np.full((profile["height"], profile["width"]), np.nan, dtype="float32"), 1)
    stats = {
        "scene": prefix,
        "area": region,
        "year": year,
        **({"Item": get(cfg, "tabular.crop")} if get(cfg, "tabular.crop") else {}),
        "status": "invalid",
        "invalid_reason": reason,
        "ndvi_mean": None,
        "ndvi_median": None,
        "ndvi_p10": None,
        "ndvi_p90": None,
        "ndvi_std": None,
        "ndvi_min": None,
        "ndvi_max": None,
        "frac_ndvi_gt": None,
        "masked_ratio": round(n_cloud / total_pixels, 4) if total_pixels else None,
        "excluded_ratio": round(n_excluded / total_pixels, 4) if total_pixels else None,
        "valid_pixels": int(n_valid),
        "grid": [None] * (int(get(cfg, "preprocessing.grid", [4, 4])[0]) * int(get(cfg, "preprocessing.grid", [4, 4])[1])),
        "grid_shape": list(get(cfg, "preprocessing.grid", [4, 4])),
        "ndvi_file": str(ndvi_path),
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    log.warning("%s : scène NDVI invalide (%s, valid_pixels=%d)", prefix, reason, n_valid)
    return stats


def compute_scene(prefix: str, cfg: dict, scene_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    log = get_logger()
    raw = path_of(cfg, "paths.raw_images")
    out_dir = path_of(cfg, "paths.interim") / "ndvi"
    out_dir.mkdir(parents=True, exist_ok=True)

    ndvi_path = out_dir / f"{prefix}_NDVI.tif"
    stats_path = out_dir / f"{prefix}_stats.json"
    if ndvi_path.exists() and stats_path.exists():
        log.info("%s : NDVI déjà calculé, ignoré", prefix)
        return json.loads(stats_path.read_text(encoding="utf-8"))

    offset = (
        scene_meta["boa_offset"]
        if scene_meta and "boa_offset" in scene_meta
        else get(cfg, "preprocessing.boa_offset")
    )
    source = get(cfg, "stac.source", "sentinel2")
    bad_classes = np.array(get(cfg, "preprocessing.scl_bad"), dtype="uint16")
    excluded_classes = np.array(get(cfg, "preprocessing.scl_excluded", []), dtype="uint16")
    threshold = get(cfg, "preprocessing.ndvi_gt")
    grid_rows, grid_cols = get(cfg, "preprocessing.grid", [4, 4])
    region = scene_meta["area"] if scene_meta else get(cfg, "alignment.image_region")
    roi_bbox = scene_meta["bbox"] if scene_meta else get(cfg, "stac.bbox")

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
                "EPSG:4326", red_src.crs, *roi_bbox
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

                if source == "landsat":
                    bad_bits = sum(1 << bit for bit in (0, 1, 2, 3, 4, 5))
                    cloud_invalid = (
                        (red_dn <= 0) | (nir_dn <= 0)
                        | ((scl_strip.astype("uint16") & bad_bits) != 0)
                    )
                    excluded = (scl_strip.astype("uint16") & (1 << 7)) != 0
                else:
                    cloud_invalid = (
                        (red_dn <= 0) | (nir_dn <= 0) | np.isin(scl_strip, bad_classes)
                    )
                    excluded = np.isin(scl_strip, excluded_classes)
                valid = ~cloud_invalid & ~excluded
                n_cloud += int(cloud_invalid.sum())
                n_excluded += int(excluded.sum())
                red = red_dn.astype("float32")
                nir = nir_dn.astype("float32")
                if source == "landsat":
                    red = red * 0.0000275 - 0.2
                    nir = nir * 0.0000275 - 0.2
                else:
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

    min_valid_pixels = int(get(cfg, "quality.min_valid_pixels", 100))
    if n_valid == 0:
        return _record_invalid_scene(
            prefix, ndvi_path, stats_path, profile,
            reason="no_valid_pixels", region=region, year=year, cfg=cfg,
            n_cloud=n_cloud, n_excluded=n_excluded, total_pixels=total_pixels, n_valid=n_valid,
        )
    if n_valid < min_valid_pixels:
        return _record_invalid_scene(
            prefix, ndvi_path, stats_path, profile,
            reason=f"too_few_valid_pixels(<{min_valid_pixels})", region=region, year=year, cfg=cfg,
            n_cloud=n_cloud, n_excluded=n_excluded, total_pixels=total_pixels, n_valid=n_valid,
        )

    mean = total_sum / n_valid
    variance = max(total_sq / n_valid - mean**2, 0.0)
    masked_ratio = n_cloud / total_pixels if total_pixels else 0.0
    excluded_ratio = n_excluded / total_pixels if total_pixels else 0.0
    max_masked = float(get(cfg, "quality.max_masked_ratio", 1.0))
    low, high = get(cfg, "quality.ndvi_mean_range", [-1.0, 1.0])
    if masked_ratio > max_masked:
        return _record_invalid_scene(
            prefix, ndvi_path, stats_path, profile,
            reason=f"masked_ratio_above_threshold({masked_ratio:.2%}>{max_masked:.0%})",
            region=region, year=year, cfg=cfg,
            n_cloud=n_cloud, n_excluded=n_excluded, total_pixels=total_pixels, n_valid=n_valid,
        )
    if not (low <= mean <= high):
        return _record_invalid_scene(
            prefix, ndvi_path, stats_path, profile,
            reason=f"ndvi_mean_out_of_range({mean:.4f} not in [{low},{high}])",
            region=region, year=year, cfg=cfg,
            n_cloud=n_cloud, n_excluded=n_excluded, total_pixels=total_pixels, n_valid=n_valid,
        )

    stats = {
        "scene": prefix,
        "area": region,
        "year": year,
        **({"Item": get(cfg, "tabular.crop")} if get(cfg, "tabular.crop") else {}),
        "status": "valid",
        "ndvi_mean": round(mean, 4),
        "ndvi_median": round(_percentile(hist_counts, edges, 0.5), 4),
        "ndvi_p10": round(_percentile(hist_counts, edges, 0.1), 4),
        "ndvi_p90": round(_percentile(hist_counts, edges, 0.9), 4),
        "ndvi_std": round(float(np.sqrt(variance)), 4),
        "ndvi_min": round(vmin, 4),
        "ndvi_max": round(vmax, 4),
        "frac_ndvi_gt": round(n_gt / n_valid, 4),
        "masked_ratio": round(masked_ratio, 4),
        "excluded_ratio": round(excluded_ratio, 4),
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
    records = [r for r in records if r.get("status", "valid") == "valid"]
    target = ndvi_dir / "image_features.csv"
    columns = [
        "area", "year", "scene", "ndvi_mean", "ndvi_median", "ndvi_p10", "ndvi_p90",
        "ndvi_std", "frac_ndvi_gt", "masked_ratio", "valid_pixels",
    ]
    if any("Item" in record for record in records):
        columns.insert(2, "Item")
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    return target


def _record_rejected_scene(cfg: dict, prefix: str) -> None:
    path = path_of(cfg, "paths.reports") / "rejected_scenes.json"
    payload = {"max_masked_ratio": get(cfg, "quality.max_masked_ratio", 1.0), "scenes": []}
    if path.is_file():
        try:
            payload.update(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass
    scenes = {str(scene) for scene in payload.get("scenes", [])}
    scenes.add(prefix)
    payload["scenes"] = sorted(scenes)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def preprocess_images(cfg: dict) -> dict[str, Any]:
    raw = path_of(cfg, "paths.raw_images")
    bands = get(cfg, "stac.bands")
    index_path = raw / "scenes_index.json"
    scenes_index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    all_prefixes = sorted({p.name.rsplit("_", 1)[0] for p in raw.glob("*_B04.tif")})
    active_prefixes = set(scenes_index) if scenes_index else set(all_prefixes)
    complete = {
        prefix for prefix in all_prefixes
        if prefix in active_prefixes
        and all((raw / f"{prefix}_{band}.tif").is_file() for band in bands)
    }
    incomplete = active_prefixes.intersection(set(all_prefixes) - complete)
    tracked_incomplete = incomplete.intersection(scenes_index)
    if tracked_incomplete:
        details = "; ".join(
            f"{prefix}: {', '.join(
                band for band in bands if not (raw / f'{prefix}_{band}.tif').is_file()
            )}" for prefix in sorted(tracked_incomplete)
        )
        raise QualityGateError(
            "Scènes Sentinel sélectionnées mais incomplètes avant le prétraitement : "
            f"{details}. Relancer l'étape ingest pour télécharger les bandes manquantes."
        )
    if incomplete:
        get_logger().warning(
            "%d fichier(s) B04 orphelin(s) ignoré(s) car la scène n'est pas complète : %s",
            len(incomplete), ", ".join(sorted(incomplete)),
        )
    prefixes = sorted(complete)
    if not prefixes:
        raise QualityGateError(f"Aucune scène complète à prétraiter dans {raw}")

    ndvi_dir = path_of(cfg, "paths.interim") / "ndvi"
    if ndvi_dir.exists():
        active = set(prefixes)
        for suffix in ("_stats.json", "_NDVI.tif"):
            for path in ndvi_dir.glob(f"*{suffix}"):
                stem = path.name[: -len(suffix)]
                if stem not in active:
                    path.unlink()

    scenes = []
    for prefix in prefixes:
        try:
            scenes.append(compute_scene(prefix, cfg, scene_meta=scenes_index.get(prefix)))
        except QualityGateError:
            _record_rejected_scene(cfg, prefix)
            raise
    valid_scenes = [s for s in scenes if s.get("status", "valid") == "valid"]
    invalid_scenes = [s for s in scenes if s.get("status") == "invalid"]
    features = _write_features_csv(cfg)
    invalid_report = ndvi_dir / "invalid_scenes.json"
    invalid_report.write_text(
        json.dumps(
            [{"scene": s["scene"], "reason": s.get("invalid_reason"), "valid_pixels": s.get("valid_pixels")} for s in invalid_scenes],
            indent=2, ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if not valid_scenes:
        raise QualityGateError(f"Aucune scène NDVI valide dans {raw}")
    return {
        "scenes": len(scenes),
        "scenes_valid": len(valid_scenes),
        "scenes_invalid": len(invalid_scenes),
        "invalid_scenes": [s["scene"] for s in invalid_scenes],
        "year_min": min(scene["year"] for scene in valid_scenes),
        "year_max": max(scene["year"] for scene in valid_scenes),
        "ndvi_mean_min": min(scene["ndvi_mean"] for scene in valid_scenes),
        "ndvi_mean_max": max(scene["ndvi_mean"] for scene in valid_scenes),
        "masked_ratio_max": max(scene["masked_ratio"] for scene in valid_scenes),
        "excluded_ratio_max": max(scene["excluded_ratio"] for scene in valid_scenes),
        "features_file": str(features),
        "invalid_report": str(invalid_report),
    }
