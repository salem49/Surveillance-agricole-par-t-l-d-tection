"""Ingestion de la modalité image : Sentinel-2 L2A via STAC.

Deux modes de téléchargement :

* ``windowed`` (défaut) : lecture directe des COG distants et écriture seule de
  la fenêtre correspondant au ``stac.bbox``, en parallèle par thread ;
* ``full`` : téléchargement complet des tuiles avec reprise HTTP Range.

Les doublons de traitement (même tuile MGRS, même date d'acquisition) sont
fusionnés en gardant la version de traitement la plus récente, puis une seule
date commune est retenue pour toutes les tuiles couvrant la zone d'étude.
"""

from __future__ import annotations

import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import planetary_computer as pc
import rasterio
import requests
from pystac_client import Client
from rasterio.windows import Window, from_bounds
from rasterio.warp import transform_bounds

from src.config import get, path_of
from src.errors import QualityGateError
from src.logging_utils import get_logger

CHUNK = 256 * 1024
PROGRESS_EVERY = 10_000_000
GDAL_OPTIONS = {
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "1",
}
TILE_RE = re.compile(r"_T(\w{5})_")
DATE_RE = re.compile(r"_(\d{8})T")


def search_items(cfg: dict) -> list:
    catalog = Client.open(get(cfg, "stac.catalog"), modifier=pc.sign_inplace)
    search = catalog.search(
        collections=[get(cfg, "stac.collection")],
        bbox=get(cfg, "stac.bbox"),
        datetime=get(cfg, "stac.datetime"),
        query={"eo:cloud_cover": {"lt": get(cfg, "stac.max_cloud")}},
    )
    return list(search.items())


def _tile_of(item) -> str | None:
    if isinstance(item, str):
        match = TILE_RE.search(item)
        return match.group(1) if match else None
    tile = item.properties.get("s2:mgrs_tile")
    if tile:
        return str(tile)
    match = TILE_RE.search(item.id)
    return match.group(1) if match else None


def _sensing_date(item) -> str:
    stamp = item.properties.get("datetime")
    if stamp:
        return stamp[:10]
    match = DATE_RE.search(item.id)
    if match:
        digits = match.group(1)
        return f"{digits[:4]}-{digits[4:6]}-{digits[6:]}"
    return ""


def _created(item) -> str:
    return str(item.properties.get("created") or item.id.rsplit("_", 1)[-1])


def _cloud(item) -> float:
    return float(item.properties.get("eo:cloud_cover", 100.0))


def _overlap_ratio(tile_bbox, roi_bbox) -> float:
    if not tile_bbox or len(tile_bbox) != 4:
        return 0.0
    left, bottom, right, top = tile_bbox
    roi_left, roi_bottom, roi_right, roi_top = roi_bbox
    width = max(0.0, min(right, roi_right) - max(left, roi_left))
    height = max(0.0, min(top, roi_top) - max(bottom, roi_bottom))
    roi_area = (roi_right - roi_left) * (roi_top - roi_bottom)
    return width * height / roi_area if roi_area > 0 else 0.0


def dedupe_items(items: list) -> list:
    """Fusionne les versions de traitement d'une même (tuile, date)."""
    best: dict[tuple, object] = {}
    for item in items:
        key = (_tile_of(item), _sensing_date(item))
        current = best.get(key)
        if current is None or _created(item) > _created(current):
            best[key] = item
    return list(best.values())


def select_items(items: list, bbox: list, max_items: int, min_overlap: float = 0.02) -> list:
    """Retient une date commune et une scène par tuile couvrant la zone."""
    candidates = [it for it in items if _overlap_ratio(it.bbox, bbox) >= min_overlap]
    by_date: dict[str, dict[str, object]] = {}
    for item in dedupe_items(candidates):
        by_date.setdefault(_sensing_date(item), {})[_tile_of(item)] = item
    if not by_date:
        return []
    best_tiles = max(
        by_date.values(),
        key=lambda tiles: (len(tiles), -sum(_cloud(it) for it in tiles.values()) / len(tiles)),
    )
    ordered = sorted(
        best_tiles.values(),
        key=lambda it: (-_overlap_ratio(it.bbox, bbox), _tile_of(it) or ""),
    )
    return ordered[:max_items]


def _scene_date(stem: str) -> str | None:
    match = DATE_RE.search(stem)
    if not match:
        return None
    digits = match.group(1)
    return f"{digits[:4]}-{digits[4:6]}-{digits[6:]}"


def _existing_scene(out_dir: Path, tile: str | None, date: str, bands: list) -> str | None:
    """Scène déjà téléchargée pour cette tuile et cette date, quel que soit l'item."""
    if not tile:
        return None
    for path in out_dir.glob(f"*_T{tile}_*_B04.tif"):
        stem = path.name[: -len("_B04.tif")]
        if _scene_date(stem) == date and all(
            (out_dir / f"{stem}_{band}.tif").exists() for band in bands
        ):
            return stem
    return None


def _windowed_download(item, band: str, out_dir: Path, bbox: list, retries: int = 3) -> bool:
    log = get_logger()
    final = out_dir / f"{item.id}_{band}.tif"
    partial = final.with_suffix(final.suffix + ".part")
    if final.exists():
        log.info("%s : déjà présent, ignoré", final.name)
        return False

    for attempt in range(1, retries + 1):
        try:
            url = pc.sign(item).assets[band].href
            with rasterio.Env(**GDAL_OPTIONS), rasterio.open(url) as src:
                left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, *bbox)
                window = from_bounds(
                    left, bottom, right, top, src.transform
                ).round_offsets().round_lengths()
                window = window.intersection(Window(0, 0, src.width, src.height))
                if window.width < 1 or window.height < 1:
                    raise QualityGateError(f"Fenêtre vide pour {item.id}/{band}")
                data = src.read(1, window=window)
                profile = {
                    "driver": "GTiff",
                    "height": data.shape[0],
                    "width": data.shape[1],
                    "count": 1,
                    "dtype": data.dtype.name,
                    "crs": src.crs,
                    "transform": src.window_transform(window),
                    "nodata": src.nodata,
                    "compress": "deflate",
                    "BIGTIFF": "IF_SAFER",
                }
            with rasterio.open(partial, "w", **profile) as dst:
                dst.write(data, 1)
            os.replace(partial, final)
            log.info(
                "%s : fenêtre %dx%d (%.1f Mo)",
                final.name, profile["width"], profile["height"],
                final.stat().st_size / 1e6,
            )
            return True
        except (rasterio.errors.RasterioIOError, requests.exceptions.RequestException, OSError) as exc:
            log.warning(
                "fenêtre %s/%s : essai %d/%d échoué (%s)",
                item.id, band, attempt, retries, type(exc).__name__,
            )
            time.sleep(2 * attempt)

    raise QualityGateError(f"Lecture fenêtrée abandonnée : {item.id}/{band}")


def _download_band(item, band: str, out_dir: Path, retries: int = 8) -> bool:
    log = get_logger()
    final = out_dir / f"{item.id}_{band}.tif"
    partial = final.with_suffix(final.suffix + ".part")
    if final.exists():
        log.info("%s : déjà présent, ignoré", final.name)
        return False

    for attempt in range(1, retries + 1):
        try:
            url = pc.sign(item).assets[band].href
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with requests.get(
                url, headers=headers, stream=True, timeout=(15, 60)
            ) as response:
                if response.status_code == 416:
                    os.replace(partial, final)
                    return True
                response.raise_for_status()
                mode = "ab" if offset and response.status_code == 206 else "wb"
                total = int(response.headers.get("Content-Length", 0))
                if response.status_code == 206:
                    total += offset
                received, last_print = offset, 0
                with partial.open(mode) as fh:
                    for chunk in response.iter_content(chunk_size=CHUNK):
                        fh.write(chunk)
                        received += len(chunk)
                        if received - last_print >= PROGRESS_EVERY:
                            pct = f"{100 * received / total:4.0f}%" if total else "   ?"
                            log.info(
                                "%s : %.0f / %.0f Mo (%s)",
                                band, received / 1e6, total / 1e6, pct,
                            )
                            last_print = received
            os.replace(partial, final)
            log.info("%s : terminé (%.1f Mo)", final.name, received / 1e6)
            return True
        except (requests.exceptions.RequestException, ConnectionError) as exc:
            log.warning(
                "essai %d/%d échoué (%s), reprise dans %ds",
                attempt, retries, type(exc).__name__, 2 * attempt,
            )
            time.sleep(2 * attempt)

    raise QualityGateError(f"Téléchargement abandonné après {retries} essais : {final.name}")


def _fetch_band(item, band: str, out_dir: Path, bbox: list, mode: str) -> bool:
    if mode == "full":
        return _download_band(item, band, out_dir)
    try:
        return _windowed_download(item, band, out_dir, bbox)
    except (QualityGateError, rasterio.errors.RasterioIOError, OSError) as exc:
        get_logger().warning(
            "lecture fenêtrée impossible (%s), repli sur le téléchargement complet", exc
        )
        return _download_band(item, band, out_dir)


def _offline_ingest(cfg: dict, out_dir: Path, bands: list) -> dict:
    log = get_logger()
    scenes = {p.name.rsplit("_", 1)[0] for p in out_dir.glob("*_B04.tif")}
    if not scenes:
        raise QualityGateError(f"Mode hors-ligne : aucune scène trouvée dans {out_dir}")
    for scene in sorted(scenes):
        for band in bands:
            if not (out_dir / f"{scene}_{band}.tif").exists():
                raise QualityGateError(f"Bande manquante pour {scene} : {band}")
    log.info("Mode hors-ligne : %d scène(s) réutilisée(s)", len(scenes))
    return {
        "mode": "offline",
        "items_found": None,
        "items_selected": None,
        "scene_date": None,
        "tiles": sorted({_tile_of(scene) for scene in scenes if _tile_of(scene)}),
        "scenes": len(scenes),
        "downloaded": 0,
        "skipped": 0,
    }


def ingest_images(cfg: dict, offline: bool = False) -> dict:
    log = get_logger()
    out_dir = path_of(cfg, "paths.raw_images")
    out_dir.mkdir(parents=True, exist_ok=True)
    bands = get(cfg, "stac.bands")

    if offline:
        return _offline_ingest(cfg, out_dir, bands)

    mode = get(cfg, "ingest.mode", "windowed")
    workers = max(1, int(get(cfg, "ingest.workers", 3)))
    min_overlap = float(get(cfg, "ingest.min_overlap", 0.02))
    max_items = int(get(cfg, "stac.max_items", 3))
    bbox = get(cfg, "stac.bbox")

    items = search_items(cfg)
    log.info("%d images trouvées", len(items))
    if not items:
        raise QualityGateError("Aucune image ne correspond aux critères STAC")

    selected = select_items(items, bbox, max_items, min_overlap)
    if not selected:
        raise QualityGateError(
            f"Aucune scène ne couvre la zone {bbox} (recouvrement minimal {min_overlap:.0%})"
        )
    scene_date = _sensing_date(selected[0])
    tiles = [_tile_of(item) for item in selected]
    log.info(
        "%d scène(s) retenue(s) — date %s, tuiles %s",
        len(selected), scene_date, ", ".join(str(t) for t in tiles),
    )

    tasks = []
    skipped = 0
    for item in selected:
        existing = _existing_scene(out_dir, _tile_of(item), _sensing_date(item), bands)
        if existing:
            log.info("%s : scène déjà présente (%s), ignorée", _tile_of(item), existing)
            skipped += len(bands)
            continue
        tasks.extend((item, band) for band in bands)

    downloaded = 0
    if tasks:
        with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futures = {
                pool.submit(_fetch_band, item, band, out_dir, bbox, mode): (item, band)
                for item, band in tasks
            }
            for future in as_completed(futures):
                item, band = futures[future]
                if future.result():
                    downloaded += 1

    return {
        "mode": "online",
        "download_mode": mode,
        "items_found": len(items),
        "items_selected": len(selected),
        "scene_date": scene_date,
        "tiles": tiles,
        "scenes": len(selected),
        "downloaded": downloaded,
        "skipped": skipped,
    }
