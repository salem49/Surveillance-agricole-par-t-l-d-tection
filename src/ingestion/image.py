"""Ingestion de la modalité image : Sentinel-2 ou Landsat via STAC.

Deux modes de téléchargement :

* ``windowed`` (défaut) : lecture directe des COG distants et écriture seule de
  la fenêtre correspondant au ``stac.bbox``, en parallèle par thread. Aucun
  repli implicite vers le téléchargement complet (``ingest.full_download_fallback``) ;
* ``full`` : téléchargement complet des tuiles avec reprise HTTP Range, uniquement
  si explicitement configuré.

Les doublons de traitement (même tuile MGRS, même date d'acquisition) sont
fusionnés en gardant la version de traitement la plus récente, puis une seule
date commune est retenue pour toutes les tuiles couvrant la zone d'étude.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import planetary_computer as pc
import pystac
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
    "GDAL_HTTP_VERSION": "1.1",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "CPL_VSIL_CURL_CHUNK_SIZE": "524288",
    "CPL_VSIL_CURL_CACHE_SIZE": "16777216",
    "GDAL_HTTP_CONNECTTIMEOUT": "30",
    "GDAL_HTTP_TIMEOUT": "120",
    "GDAL_HTTP_LOW_SPEED_LIMIT": "512",
    "GDAL_HTTP_LOW_SPEED_TIME": "30",
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "2",
}
WINDOWED_RETRIES = 5
_THREAD_LOCAL = threading.local()
_SIGN_LOCK = threading.Lock()


def _is_readable_raster(path: Path) -> bool:
    """Reject HTML/error pages accidentally saved with a .tif suffix."""
    if not path.is_file() or path.stat().st_size < 256:
        return False
    try:
        with rasterio.open(path) as dataset:
            return dataset.width > 0 and dataset.height > 0 and dataset.count >= 1
    except (rasterio.errors.RasterioError, OSError):
        return False


def _gdal_options(cfg: dict | None = None) -> dict[str, str]:
    options = dict(GDAL_OPTIONS)
    if cfg is not None:
        max_retry = get(cfg, "ingest.gdal_http_max_retry")
        if max_retry is not None:
            options["GDAL_HTTP_MAX_RETRY"] = str(int(max_retry))
    return options


def _http_session() -> requests.Session:
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        _THREAD_LOCAL.session = session
    return session


BAND_ASSET_ALIASES = {
    "B04": ("B04", "red"),
    "B08": ("B08", "nir"),
    "SCL": ("SCL", "scl"),
}


def _asset_for_band(item, band: str, cfg: dict | None = None):
    source = get(cfg, "stac.source", "sentinel2") if cfg else "sentinel2"
    aliases = BAND_ASSET_ALIASES
    if source == "landsat":
        aliases = {"B04": ("red",), "B08": ("nir08",), "SCL": ("qa_pixel",)}
    for key in aliases.get(band, (band, band.lower())):
        if key in item.assets:
            return item.assets[key]
    raise KeyError(f"Asset introuvable pour la bande {band} dans {item.id}")


def _signed_band_href(item, band: str, refresh: bool = False, cfg: dict | None = None) -> str:
    """Re-signe l'asset : les SAS périmés sont systématiquement régénérés."""
    original = _asset_for_band(item, band, cfg).href
    href = original.split("?", 1)[0] if "se=" in original or "sig=" in original else original
    with _SIGN_LOCK:
        if refresh:
            pc.sas.TOKEN_CACHE.clear()
        try:
            signed = pc.sign_url(href)
        except Exception:
            pc.sas.TOKEN_CACHE.clear()
            signed = pc.sign_url(href)
    if signed == href and ("se=" in original or "sig=" in original):
        with _SIGN_LOCK:
            pc.sas.TOKEN_CACHE.clear()
            signed = pc.sign_url(href)
    return signed


def _is_expired_sas_error(exc: BaseException) -> bool:
    message = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in message for marker in ("403", "401", "forbidden", "expired", "access denied"))


TILE_RE = re.compile(r"_T(\w{5})_|_(\d{2}[A-Z]{3})_")
DATE_RE = re.compile(r"_(\d{8})(?:T|_)")


def search_items(cfg: dict) -> list:
    catalog = Client.open(get(cfg, "stac.catalog"), modifier=pc.sign_inplace)
    search = catalog.search(
        collections=[get(cfg, "stac.collection")],
        bbox=get(cfg, "stac.bbox"),
        datetime=get(cfg, "stac.datetime"),
        query={"eo:cloud_cover": {"lt": get(cfg, "stac.max_cloud")}},
    )
    return [item for item in search.items() if _is_supported_item(item, cfg)]


def _tile_of(item) -> str | None:
    if isinstance(item, str):
        match = TILE_RE.search(item)
        return (match.group(1) or match.group(2)) if match else None
    tile = item.properties.get("s2:mgrs_tile")
    if tile:
        return str(tile)
    grid_code = item.properties.get("grid:code")
    if isinstance(grid_code, str) and grid_code.startswith("MGRS-"):
        return grid_code[5:]
    match = TILE_RE.search(item.id)
    return (match.group(1) or match.group(2)) if match else None


def _item_stem_id(item) -> str:
    product_uri = item.properties.get("s2:product_uri")
    if isinstance(product_uri, str) and product_uri.strip():
        return product_uri.removesuffix(".SAFE")
    return item.id


def _is_supported_item(item, cfg: dict) -> bool:
    """Keep only items whose platform and required assets match the source."""
    source = get(cfg, "stac.source", "sentinel2")
    if source == "landsat":
        props = getattr(item, "properties", {}) or {}
        platform = str(props.get("platform") or "").lower()
        item_id = str(getattr(item, "id", "")).upper()
        if platform not in {"landsat-8", "landsat-9"} and not item_id.startswith(("LC08_", "LC09_")):
            return False
    try:
        for band in get(cfg, "stac.bands"):
            _asset_for_band(item, band, cfg)
    except KeyError:
        return False
    return True


def _boa_offset_for_item(item) -> float | None:
    props = getattr(item, "properties", {}) or {}
    if "earthsearch:boa_offset_applied" not in props:
        return None
    if props.get("earthsearch:boa_offset_applied"):
        return 0.0
    try:
        baseline = float(props.get("s2:processing_baseline") or 0.0)
    except (TypeError, ValueError):
        baseline = 0.0
    return 1000.0 if baseline >= 4.0 else 0.0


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


def _windowed_download(
    item, band: str, out_dir: Path, bbox: list, retries: int = WINDOWED_RETRIES,
    stem: str | None = None, cfg: dict | None = None,
) -> bool:
    log = get_logger()
    filename_stem = stem or item.id
    final = out_dir / f"{filename_stem}_{band}.tif"
    partial = final.with_suffix(final.suffix + ".part")
    if final.exists():
        if _is_readable_raster(final):
            log.info("%s : déjà présent, ignoré", final.name)
            return False
        log.warning("%s : fichier TIFF invalide, nouveau téléchargement", final.name)
        final.unlink(missing_ok=True)

    refresh = False
    for attempt in range(1, retries + 1):
        try:
            url = _signed_band_href(item, band, refresh=refresh or attempt > 1, cfg=cfg)
            with rasterio.Env(**_gdal_options(cfg)), rasterio.open(url) as src:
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
            if not _is_readable_raster(partial):
                raise rasterio.errors.RasterioIOError("réponse distante non-TIFF")
            os.replace(partial, final)
            log.info(
                "%s : fenêtre %dx%d (%.1f Mo)",
                final.name, profile["width"], profile["height"],
                final.stat().st_size / 1e6,
            )
            return True
        except (rasterio.errors.RasterioIOError, requests.exceptions.RequestException, OSError) as exc:
            refresh = _is_expired_sas_error(exc)
            log.warning(
                "fenêtre %s/%s : essai %d/%d échoué (%s)%s",
                item.id, band, attempt, retries, type(exc).__name__,
                " — SAS re-signé" if refresh else "",
            )
            time.sleep(2 * attempt)

    raise QualityGateError(f"Lecture fenêtrée abandonnée : {item.id}/{band}")


def _download_band(
    item, band: str, out_dir: Path, retries: int = 8, stem: str | None = None,
    cfg: dict | None = None,
) -> bool:
    log = get_logger()
    filename_stem = stem or item.id
    final = out_dir / f"{filename_stem}_{band}.tif"
    partial = final.with_suffix(final.suffix + ".part")
    if final.exists():
        if _is_readable_raster(final):
            log.info("%s : déjà présent, ignoré", final.name)
            return False
        log.warning("%s : fichier TIFF invalide, nouveau téléchargement", final.name)
        final.unlink(missing_ok=True)

    refresh = False
    for attempt in range(1, retries + 1):
        try:
            url = _signed_band_href(item, band, refresh=refresh or attempt > 1, cfg=cfg)
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with _http_session().get(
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
            if not _is_readable_raster(final):
                final.unlink(missing_ok=True)
                raise rasterio.errors.RasterioIOError("réponse distante non-TIFF")
            log.info("%s : terminé (%.1f Mo)", final.name, received / 1e6)
            return True
        except (requests.exceptions.RequestException, ConnectionError,
                rasterio.errors.RasterioIOError, OSError) as exc:
            refresh = _is_expired_sas_error(exc)
            log.warning(
                "essai %d/%d échoué (%s), reprise dans %ds%s",
                attempt, retries, type(exc).__name__, 2 * attempt,
                " — SAS re-signé" if refresh else "",
            )
            time.sleep(2 * attempt)

    raise QualityGateError(f"Téléchargement abandonné après {retries} essais : {final.name}")


def _fetch_band(
    item, band: str, out_dir: Path, bbox: list, mode: str, stem: str | None = None,
    cfg: dict | None = None, allow_full_fallback: bool = False,
) -> bool:
    try:
        if mode == "full":
            return _download_band(item, band, out_dir, stem=stem, cfg=cfg)
        if not allow_full_fallback:
            return _windowed_download(item, band, out_dir, bbox, stem=stem, cfg=cfg)
        return _windowed_download(item, band, out_dir, bbox, stem=stem, cfg=cfg)
    except (QualityGateError, rasterio.errors.RasterioIOError, OSError) as exc:
        if mode == "full" or not allow_full_fallback:
            _record_failed_item(cfg, item)
            raise
        get_logger().warning(
            "lecture fenêtrée impossible (%s), repli explicite sur le téléchargement complet", exc
        )
        try:
            return _download_band(item, band, out_dir, stem=stem, cfg=cfg)
        except (QualityGateError, rasterio.errors.RasterioIOError, OSError):
            _record_failed_item(cfg, item)
            raise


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


def _area_slug(area: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", area).strip("_")


def _search_region_year(
    catalog_url: str, collection: str, bbox: list, year: int, season: str, max_cloud: float,
    retries: int = 4,
) -> list:
    start_md, end_md = season.split("/", 1)
    payload = {
        "collections": [collection],
        "bbox": bbox,
        "datetime": f"{year}-{start_md}T00:00:00Z/{year}-{end_md}T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": max_cloud}},
        "limit": 40,
    }
    url = f"{catalog_url.rstrip('/')}/search"
    session = _http_session()
    for attempt in range(1, retries + 1):
        try:
            resp = session.post(url, json=payload, timeout=40)
            resp.raise_for_status()
            features = resp.json().get("features", [])
            items = []
            for feat in features:
                cloud = float(feat.get("properties", {}).get("eo:cloud_cover", 100.0))
                if cloud < max_cloud:
                    items.append(pystac.Item.from_dict(feat))
            return items
        except requests.exceptions.RequestException as exc:
            if attempt == retries:
                raise QualityGateError(f"Recherche STAC abandonnée ({bbox}, {year}) : {exc}") from exc
            time.sleep(2 * attempt)
    return []


def _quality_rejected_stems(cfg: dict) -> set[str]:
    """Return scenes rejected by the previous NDVI quality report."""
    stats_dir = path_of(cfg, "paths.interim") / "ndvi"
    limit = float(get(cfg, "quality.max_masked_ratio", 1.0))
    rejected: set[str] = set()
    rejected_path = path_of(cfg, "paths.reports") / "rejected_scenes.json"
    if rejected_path.is_file():
        try:
            stored = json.loads(rejected_path.read_text(encoding="utf-8"))
            rejected.update(str(scene) for scene in stored.get("scenes", []))
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass
    for stats_path in stats_dir.glob("*_stats.json"):
        try:
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            if float(stats.get("masked_ratio", 0.0)) > limit:
                rejected.add(str(stats.get("scene") or stats_path.name[:-len("_stats.json")]))
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue
    rejected_path.parent.mkdir(parents=True, exist_ok=True)
    rejected_path.write_text(
        json.dumps({"max_masked_ratio": limit, "scenes": sorted(rejected)}, indent=2),
        encoding="utf-8",
    )
    return rejected


def _failed_item_ids(cfg: dict) -> set[str]:
    path = path_of(cfg, "paths.reports") / "rejected_items.json"
    if not path.is_file():
        return set()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return {str(value) for value in payload.get("items", [])}
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return set()


def _record_failed_item(cfg: dict | None, item) -> None:
    if cfg is None:
        return
    path = path_of(cfg, "paths.reports") / "rejected_items.json"
    items = _failed_item_ids(cfg)
    items.add(str(getattr(item, "id", item)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"items": sorted(items)}, indent=2), encoding="utf-8")


def _existing_region_year_stems(
    out_dir: Path, slug: str, year: int, bands: list, rejected: set[str] | None = None,
    cfg: dict | None = None,
) -> list[str]:
    matches: list[tuple[int, str]] = []
    rejected = rejected or set()
    for path in sorted(out_dir.glob(f"{slug}__*_B04.tif")):
        stem = path.name[: -len("_B04.tif")]
        scene_date = _scene_date(stem)
        source = get(cfg, "stac.source", "sentinel2") if cfg else "sentinel2"
        product_id = stem.split("__", 1)[-1].upper()
        if source == "landsat" and not product_id.startswith(("LC08_", "LC09_")):
            continue
        if (scene_date is not None and int(scene_date[:4]) == year
                and stem not in rejected
                and all(_is_readable_raster(out_dir / f"{stem}_{band}.tif") for band in bands)):
            matches.append((path.stat().st_size, stem))
    matches.sort(reverse=True)
    return [matches[0][1]] if matches else []

def _covers_roi(item, bbox: list) -> bool:
    ring = item.geometry["coordinates"][0]

    def inside(x, y):
        hit = False
        for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                hit = not hit
        return hit

    left, bottom, right, top = bbox
    return all(inside(x, y) for x in (left, right) for y in (bottom, top))
def _ingest_multi_regions(cfg: dict, out_dir: Path, bands: list) -> dict:
    log = get_logger()
    regions: dict = get(cfg, "regions")
    mode = get(cfg, "ingest.mode", "windowed")
    workers = max(1, int(get(cfg, "ingest.workers", 4)))
    min_overlap = float(get(cfg, "ingest.min_overlap", 0.02))
    max_items = int(get(cfg, "stac.max_items", 1))
    max_cloud = float(get(cfg, "stac.max_cloud", 40))
    allow_fallback = bool(get(cfg, "ingest.full_download_fallback", True))
    season = get(cfg, "stac.season", "03-01/06-30")
    catalog_url = get(cfg, "stac.catalog")
    collection = get(cfg, "stac.collection")
    year_min = int(get(cfg, "tabular.year_min"))
    year_max = int(get(cfg, "tabular.year_max"))

    index_path = out_dir / "scenes_index.json"
    previous_index: dict[str, dict] = {}
    if index_path.exists():
        previous_index = json.loads(index_path.read_text(encoding="utf-8"))
    # Rebuild the active manifest: old runs may have left several scenes for
    # the same region/year, including scenes rejected by the NDVI quality gate.
    scenes_index: dict[str, dict] = {}
    rejected_stems = _quality_rejected_stems(cfg)
    failed_item_ids = _failed_item_ids(cfg)
    for stem in rejected_stems:
        scenes_index.pop(stem, None)
    rejected_dates = {
        (stem.split("__", 1)[0], _scene_date(stem)) for stem in rejected_stems
    }

    skipped = 0
    downloaded = 0
    missing_pairs: list[tuple[str, int]] = []
    selected_count = 0

    pairs = [
        (area, bbox, year)
        for area, bbox in regions.items()
        for year in range(year_min, year_max + 1)
    ]

    def _search_pair(pair: tuple[str, list, int]):
        area, bbox, year = pair
        slug = _area_slug(area)
        existing = _existing_region_year_stems(out_dir, slug, year, bands, rejected_stems, cfg)
        if existing:
            return ("existing", area, bbox, year, existing, None)
        items = []
        for cloud_limit in (max_cloud, 60, 80):
            found = _search_region_year(
                catalog_url, collection, bbox, year, season, cloud_limit
            )
            items = [
                item for item in found
                if (
                    _is_supported_item(item, cfg)
                    and _covers_roi(item, bbox)
                    and str(getattr(item, "id", "")) not in failed_item_ids
                    and f"{slug}__{_item_stem_id(item)}" not in rejected_stems
                    and (slug, _sensing_date(item)) not in rejected_dates
                )
            ]
            if items:
                break
        chosen = select_items(items, bbox, max_items, min_overlap)
        if not chosen:
            return ("missing", area, bbox, year, None, None)
        return ("fetch", area, bbox, year, slug, chosen)

    search_workers = min(max(workers, 8), 16, max(1, len(pairs)))
    with ThreadPoolExecutor(max_workers=search_workers) as pool:
        search_results = list(pool.map(_search_pair, pairs))

    fetch_tasks: list[tuple] = []
    pending_meta: dict[str, dict] = {}
    pending_bands: dict[str, set[str]] = {}
    for kind, area, bbox, year, slug_or_stems, chosen in search_results:
        if kind == "existing":
            for stem in slug_or_stems:
                prev_offset = previous_index.get(stem, {}).get("boa_offset")
                meta = {
                    "area": area, "bbox": bbox, "year": year,
                    "tile": _tile_of(stem), "date": _scene_date(stem),
                }
                if prev_offset is not None:
                    meta["boa_offset"] = prev_offset
                scenes_index[stem] = meta
                skipped += len(bands)
                selected_count += 1
        elif kind == "missing":
            missing_pairs.append((area, year))
            source = get(cfg, "stac.source", "sentinel2")
            log.warning("Aucune scène %s compatible pour %s (%d)", source, area, year)
        else:
            for item in chosen:
                stem = f"{slug_or_stems}__{_item_stem_id(item)}"
                meta = {
                    "area": area, "bbox": bbox, "year": year,
                    "tile": _tile_of(item), "date": _sensing_date(item),
                }
                boa_offset = _boa_offset_for_item(item)
                if boa_offset is not None:
                    meta["boa_offset"] = boa_offset
                pending_meta[stem] = meta
                pending_bands[stem] = set()
                selected_count += 1
                for band in bands:
                    fetch_tasks.append((item, band, bbox, stem))

    index_path.write_text(
        json.dumps(scenes_index, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if fetch_tasks:
        with ThreadPoolExecutor(max_workers=min(workers, len(fetch_tasks))) as pool:
            futures = {
                pool.submit(
                    _fetch_band, item, band, out_dir, bbox, mode, stem, cfg, allow_fallback
                ): (stem, band)
                for item, band, bbox, stem in fetch_tasks
            }
            for future in as_completed(futures):
                stem, band = futures[future]
                if future.result():
                    downloaded += 1
                pending_bands[stem].add(band)
                if pending_bands[stem] == set(bands):
                    scenes_index[stem] = pending_meta[stem]
                    index_path.write_text(
                        json.dumps(scenes_index, indent=2, ensure_ascii=False), encoding="utf-8"
                    )

    log.info(
        "Ingestion multi-régions : %d scène(s), %d bande(s) téléchargée(s), %d ignorée(s), %d manquante(s)",
        selected_count, downloaded, skipped, len(missing_pairs),
    )

    incomplete: dict[str, list[str]] = {}
    for red_path in out_dir.glob("*_B04.tif"):
        stem = red_path.name[: -len("_B04.tif")]
        missing = [band for band in bands if not (out_dir / f"{stem}_{band}.tif").is_file()]
        if missing and stem in scenes_index:
            incomplete[stem] = missing
        elif missing:
            log.warning("Scène B04 orpheline ignorée : %s (bandes manquantes: %s)", stem, missing)
    if incomplete:
        details = "; ".join(
            f"{stem}: {', '.join(missing)}" for stem, missing in sorted(incomplete.items())
        )
        raise QualityGateError(
            "Ingestion terminée avec des scènes incomplètes : "
            f"{details}. Relancer l'étape ingest après correction du téléchargement."
        )
    return {
        "mode": "online",
        "download_mode": mode,
        "regions": len(regions),
        "years": [year_min, year_max],
        "scenes": selected_count,
        "downloaded": downloaded,
        "skipped": skipped,
        "missing_pairs": missing_pairs,
    }


def ingest_images(cfg: dict, offline: bool = False) -> dict:
    log = get_logger()
    out_dir = path_of(cfg, "paths.raw_images")
    out_dir.mkdir(parents=True, exist_ok=True)
    bands = get(cfg, "stac.bands")

    if offline:
        return _offline_ingest(cfg, out_dir, bands)

    if isinstance(get(cfg, "regions"), dict):
        return _ingest_multi_regions(cfg, out_dir, bands)

    mode = get(cfg, "ingest.mode", "windowed")
    workers = max(1, int(get(cfg, "ingest.workers", 3)))
    min_overlap = float(get(cfg, "ingest.min_overlap", 0.02))
    max_items = int(get(cfg, "stac.max_items", 3))
    allow_fallback = bool(get(cfg, "ingest.full_download_fallback", False))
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
                pool.submit(
                    _fetch_band, item, band, out_dir, bbox, mode, None, cfg, allow_fallback
                ): (item, band)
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
