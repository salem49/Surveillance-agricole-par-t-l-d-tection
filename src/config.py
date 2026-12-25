"""Chargement de la configuration externalisée (Tâche 3, partie A)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_config(cfg: Any, source: str = "<mapping>") -> dict[str, Any]:
    """Validate the supported configuration contract before any pipeline work."""
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration invalide : {source} doit contenir un mapping YAML")

    required = {
        "project": ("name", "seed"),
        "paths": ("raw_images", "raw_tabular", "interim", "processed", "reports", "manifests"),
        "stac": ("catalog", "collection", "bbox", "datetime", "max_cloud", "max_items", "bands"),
        "ingest": ("mode", "workers", "min_overlap"),
        "preprocessing": ("boa_offset", "ndvi_gt", "scl_bad", "scl_excluded", "grid", "roi"),
        "tabular": ("year_min", "year_max", "drop_incomplete"),
        "quality": ("max_missing_ratio", "max_masked_ratio", "ndvi_mean_range", "min_rows_per_year", "require_overlap"),
        "alignment": ("image_region", "keys"),
        "split": ("strategy", "train_years", "val_years", "test_years"),
        "fusion": ("approach", "hidden", "image_features", "tabular_features", "target"),
        "model": ("latent_dim", "dropout"),
        "training": ("seeds", "batch_size", "epochs", "learning_rate", "weight_decay",
                     "early_stopping_patience", "modality_dropout", "num_workers", "device",
                     "tracking_uri", "tracking_experiment", "scientific_data_approved", "author"),
        "reporting": ("data_card", "stats", "quality_html"),
    }
    for section, keys in required.items():
        value = cfg.get(section)
        if not isinstance(value, dict):
            raise ValueError(f"Configuration invalide : section '{section}' absente ou non-mapping")
        missing = [key for key in keys if key not in value]
        if missing:
            raise ValueError(f"Configuration invalide : clés absentes dans '{section}' : {missing}")

    def fail(path: str, expected: str) -> None:
        raise ValueError(f"Configuration invalide : '{path}' {expected}")

    for key in required["paths"]:
        value = cfg["paths"][key]
        if not isinstance(value, str) or not value.strip():
            fail(f"paths.{key}", "doit être un chemin non vide")
    for key in ("data_card", "stats", "quality_html"):
        value = cfg["reporting"][key]
        if not isinstance(value, str) or not value.strip():
            fail(f"reporting.{key}", "doit être un chemin non vide")

    if not isinstance(cfg["project"]["name"], str) or not cfg["project"]["name"].strip():
        fail("project.name", "doit être une chaîne non vide")
    if not _is_int(cfg["project"]["seed"]) or cfg["project"]["seed"] < 0:
        fail("project.seed", "doit être un entier positif ou nul")
    stac = cfg["stac"]
    if not isinstance(stac["catalog"], str) or not stac["catalog"].startswith(("https://", "http://")):
        fail("stac.catalog", "doit être une URL HTTP(S)")
    if not isinstance(stac["collection"], str) or not stac["collection"].strip():
        fail("stac.collection", "doit être une chaîne non vide")
    bbox = stac["bbox"]
    if (not isinstance(bbox, list) or len(bbox) != 4
            or any(not isinstance(x, (int, float)) or isinstance(x, bool) for x in bbox)):
        fail("stac.bbox", "doit contenir quatre coordonnées numériques")
    west, south, east, north = bbox
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        fail("stac.bbox", "doit être une emprise WGS84 valide")
    if not isinstance(stac["datetime"], str) or "/" not in stac["datetime"]:
        fail("stac.datetime", "doit être un intervalle temporel STAC")
    try:
        start, end = stac["datetime"].split("/", 1)
        from datetime import date
        date.fromisoformat(start[:10])
        date.fromisoformat(end[:10])
        if date.fromisoformat(start[:10]) > date.fromisoformat(end[:10]):
            fail("stac.datetime", "doit être chronologique")
    except (ValueError, TypeError):
        fail("stac.datetime", "doit contenir deux dates ISO valides")
    if (not isinstance(stac["bands"], list)
            or any(not isinstance(band, str) for band in stac["bands"])
            or set(stac["bands"]) != {"B04", "B08", "SCL"}
            or len(stac["bands"]) != 3):
        fail("stac.bands", "doit être exactement [B04, B08, SCL] pour le prétraitement actuel")
    if "source" in stac and stac["source"] not in ("sentinel2", "landsat"):
        fail("stac.source", "doit valoir 'sentinel2' ou 'landsat'")
    if not _is_int(stac["max_items"]) or stac["max_items"] < 1:
        fail("stac.max_items", "doit être un entier positif")
    for key in ("max_cloud",):
        if not isinstance(stac[key], (int, float)) or isinstance(stac[key], bool) or not 0 <= stac[key] <= 100:
            fail(f"stac.{key}", "doit être compris entre 0 et 100")
    if "season" in stac:
        season = stac["season"]
        if not isinstance(season, str) or "/" not in season:
            fail("stac.season", "doit être au format MM-DD/MM-DD")

    if "regions" in cfg:
        regions = cfg["regions"]
        if not isinstance(regions, dict) or not regions:
            fail("regions", "doit être un mapping non vide {zone: [west, south, east, north]}")
        for area, area_bbox in regions.items():
            if not isinstance(area, str) or not area.strip():
                fail("regions", "chaque clé de région doit être une chaîne non vide")
            if (not isinstance(area_bbox, list) or len(area_bbox) != 4
                    or any(not isinstance(x, (int, float)) or isinstance(x, bool) for x in area_bbox)):
                fail(f"regions.{area}", "doit contenir quatre coordonnées numériques")
            w, s, e, n = area_bbox
            if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
                fail(f"regions.{area}", "doit être une emprise WGS84 valide")

    ingest = cfg["ingest"]
    if ingest["mode"] not in ("full", "windowed"):
        fail("ingest.mode", "doit valoir 'full' ou 'windowed'")
    if not _is_int(ingest["workers"]) or ingest["workers"] < 1:
        fail("ingest.workers", "doit être un entier positif")
    if (not isinstance(ingest["min_overlap"], (int, float))
            or isinstance(ingest["min_overlap"], bool)
            or not math.isfinite(ingest["min_overlap"])
            or not 0 <= ingest["min_overlap"] <= 1):
        fail("ingest.min_overlap", "doit être compris entre 0 et 1")
    if "gdal_http_max_retry" in ingest:
        if not _is_int(ingest["gdal_http_max_retry"]) or ingest["gdal_http_max_retry"] < 1:
            fail("ingest.gdal_http_max_retry", "doit être un entier positif")
    if "full_download_fallback" in ingest and not isinstance(ingest["full_download_fallback"], bool):
        fail("ingest.full_download_fallback", "doit être booléen")

    preprocessing = cfg["preprocessing"]
    if (not isinstance(preprocessing["boa_offset"], (int, float))
            or isinstance(preprocessing["boa_offset"], bool)
            or not math.isfinite(preprocessing["boa_offset"])):
        fail("preprocessing.boa_offset", "doit être numérique")
    if (not isinstance(preprocessing["ndvi_gt"], (int, float))
            or isinstance(preprocessing["ndvi_gt"], bool)
            or not math.isfinite(preprocessing["ndvi_gt"])
            or not -1 <= preprocessing["ndvi_gt"] <= 1):
        fail("preprocessing.ndvi_gt", "doit être compris entre -1 et 1")
    for key in ("scl_bad", "scl_excluded"):
        values = preprocessing[key]
        if (not isinstance(values, list) or any(not _is_int(v) or not 0 <= v <= 11 for v in values)
                or len(values) != len(set(values))):
            fail(f"preprocessing.{key}", "doit être une liste sans doublons de classes SCL 0–11")
    grid = preprocessing["grid"]
    if not isinstance(grid, list) or len(grid) != 2 or any(not _is_int(x) or x < 1 for x in grid):
        fail("preprocessing.grid", "doit contenir deux entiers positifs")
    if not isinstance(preprocessing["roi"], bool):
        fail("preprocessing.roi", "doit être booléen")

    tabular = cfg["tabular"]
    if not all(_is_int(tabular[k]) for k in ("year_min", "year_max")) or tabular["year_min"] > tabular["year_max"]:
        fail("tabular.year_min/year_max", "doivent être des entiers ordonnés")
    if not isinstance(tabular["drop_incomplete"], bool):
        fail("tabular.drop_incomplete", "doit être booléen")
    if "source" in tabular and tabular["source"] not in ("legacy", "owid_nasa_power"):
        fail("tabular.source", "doit valoir 'legacy' ou 'owid_nasa_power'")
    if "crop" in tabular and (not isinstance(tabular["crop"], str) or not tabular["crop"].strip()):
        fail("tabular.crop", "doit être une chaîne non vide")
    quality = cfg["quality"]
    for key in ("max_missing_ratio", "max_masked_ratio"):
        if not isinstance(quality[key], (int, float)) or isinstance(quality[key], bool) or not 0 <= quality[key] <= 1:
            fail(f"quality.{key}", "doit être compris entre 0 et 1")
    bounds = quality["ndvi_mean_range"]
    if (not isinstance(bounds, list) or len(bounds) != 2
            or any(not isinstance(x, (int, float)) for x in bounds)
            or not -1 <= bounds[0] < bounds[1] <= 1):
        fail("quality.ndvi_mean_range", "doit être un intervalle croissant dans [-1, 1]")
    if not _is_int(quality["min_rows_per_year"]) or quality["min_rows_per_year"] < 1:
        fail("quality.min_rows_per_year", "doit être un entier positif")
    if not isinstance(quality["require_overlap"], bool):
        fail("quality.require_overlap", "doit être booléen")

    alignment = cfg["alignment"]
    if not isinstance(alignment["image_region"], str) or not alignment["image_region"].strip():
        fail("alignment.image_region", "doit être une chaîne non vide")
    if alignment["keys"] != ["Area", "Year"]:
        fail("alignment.keys", "doit actuellement être exactement ['Area', 'Year']")

    split = cfg["split"]
    if split["strategy"] != "temporal":
        fail("split.strategy", "la seule stratégie implémentée est 'temporal'")
    for key in ("train_years", "val_years", "test_years"):
        if not isinstance(split[key], list) or any(not _is_int(y) for y in split[key]):
            fail(f"split.{key}", "doit être une liste d'années entières")
        if not split[key] or len(split[key]) != len(set(split[key])):
            fail(f"split.{key}", "doit être non vide et sans doublons")
    year_sets = {key: set(split[key]) for key in ("train_years", "val_years", "test_years")}
    for left, right in (("train_years", "val_years"), ("train_years", "test_years"), ("val_years", "test_years")):
        if year_sets[left] & year_sets[right]:
            fail(f"split.{left}/{right}", "ne doivent pas se chevaucher")
    if not (max(year_sets["train_years"]) < min(year_sets["val_years"])
            and max(year_sets["val_years"]) < min(year_sets["test_years"])):
        fail("split.train_years/val_years/test_years", "doivent être strictement chronologiques")
    configured_years = split["train_years"] + split["val_years"] + split["test_years"]
    if any(year < tabular["year_min"] or year > tabular["year_max"] for year in configured_years):
        fail("split.val_years/test_years", "doivent appartenir à la période tabulaire configurée")
    for key in ("min_train_rows", "min_val_rows", "min_test_rows", "min_rows_per_year"):
        if key in split and (not _is_int(split[key]) or split[key] < 1):
            fail(f"split.{key}", "doit être un entier positif")

    fusion = cfg["fusion"]
    if fusion["approach"] != "early":
        fail("fusion.approach", "le prototype disponible implémente uniquement 'early'")
    if not _is_int(fusion["hidden"]) or fusion["hidden"] < 1:
        fail("fusion.hidden", "doit être un entier positif")
    for key in ("image_features", "tabular_features"):
        values = fusion[key]
        if not isinstance(values, list) or not values or any(not isinstance(v, str) or not v for v in values):
            fail(f"fusion.{key}", "doit être une liste non vide de noms de colonnes")
        if len(set(values)) != len(values):
            fail(f"fusion.{key}", "ne doit pas contenir de doublons")
    if not isinstance(fusion["target"], str) or not fusion["target"].strip():
        fail("fusion.target", "doit être une chaîne non vide")
    if fusion["target"] in fusion["image_features"] + fusion["tabular_features"]:
        fail("fusion.target", "ne peut pas être utilisé comme caractéristique d'entrée")
    model = cfg["model"]
    if not _is_int(model["latent_dim"]) or model["latent_dim"] < 1:
        fail("model.latent_dim", "doit être un entier positif")
    if not isinstance(model["dropout"], (int, float)) or isinstance(model["dropout"], bool) or not 0 <= model["dropout"] < 1:
        fail("model.dropout", "doit être compris dans [0, 1)")
    training = cfg["training"]
    if (not isinstance(training["seeds"], list) or not training["seeds"]
            or any(not _is_int(seed) or seed < 0 for seed in training["seeds"])
            or len(set(training["seeds"])) != len(training["seeds"])):
        fail("training.seeds", "doit être une liste non vide de graines entières uniques et non négatives")
    if training["scientific_data_approved"] and len(training["seeds"]) < 3:
        fail("training.seeds", "une expérimentation scientifique doit prévoir au moins trois graines")
    for key in ("batch_size", "epochs", "early_stopping_patience"):
        if not _is_int(training[key]) or training[key] < 1:
            fail(f"training.{key}", "doit être un entier positif")
    if not _is_int(training["num_workers"]) or training["num_workers"] < 0:
        fail("training.num_workers", "doit être un entier positif ou nul")
    if not isinstance(training["learning_rate"], (int, float)) or isinstance(training["learning_rate"], bool) or not math.isfinite(training["learning_rate"]) or training["learning_rate"] <= 0:
        fail("training.learning_rate", "doit être un réel fini strictement positif")
    if not isinstance(training["weight_decay"], (int, float)) or isinstance(training["weight_decay"], bool) or not math.isfinite(training["weight_decay"]) or training["weight_decay"] < 0:
        fail("training.weight_decay", "doit être un réel fini positif ou nul")
    if not isinstance(training["modality_dropout"], (int, float)) or isinstance(training["modality_dropout"], bool) or not 0 <= training["modality_dropout"] < 1:
        fail("training.modality_dropout", "doit être compris dans [0, 1)")
    if training["device"] not in ("auto", "cpu", "cuda"):
        fail("training.device", "doit être 'auto', 'cpu' ou 'cuda'")
    for key in ("tracking_uri", "tracking_experiment", "author"):
        if not isinstance(training[key], str) or not training[key].strip():
            fail(f"training.{key}", "doit être une chaîne non vide")
    if not isinstance(training["scientific_data_approved"], bool):
        fail("training.scientific_data_approved", "doit être booléen")
    if "optimization" in cfg:
        opt_section = cfg["optimization"]
        if not isinstance(opt_section, dict):
            fail("optimization", "doit être un mapping")
        required_opt = (
            "variants", "reference_candidate", "final_model_selected", "sampler", "pruner",
            "seed", "n_trials", "timeout_seconds", "max_epochs", "early_stopping_patience",
            "prune_startup_trials", "prune_warmup_epochs", "prune_interval",
            "robustness_seeds", "search_space",
        )
        missing = [key for key in required_opt if key not in opt_section]
        if missing:
            fail("optimization", f"clés absentes : {missing}")
        variants = opt_section["variants"]
        allowed = {"image_only", "tabular_only", "simple_fusion", "selected_fusion"}
        if not isinstance(variants, list) or len(variants) != 4 or set(variants) != allowed:
            fail("optimization.variants", "doit contenir exactement les quatre variantes à budget comparable")
        if opt_section["reference_candidate"] not in variants:
            fail("optimization.reference_candidate", "doit figurer dans optimization.variants")
        if opt_section["sampler"] != "tpe":
            fail("optimization.sampler", "doit valoir 'tpe'")
        if opt_section["pruner"] != "median":
            fail("optimization.pruner", "doit valoir 'median'")
        if not isinstance(opt_section["final_model_selected"], bool):
            fail("optimization.final_model_selected", "doit être booléen")
        if opt_section["final_model_selected"]:
            fail("optimization.final_model_selected", "doit rester false avant promotion explicite")
        if not _is_int(opt_section["seed"]) or opt_section["seed"] < 0:
            fail("optimization.seed", "doit être un entier positif ou nul")
        for key in ("n_trials", "timeout_seconds", "max_epochs", "early_stopping_patience",
                    "prune_startup_trials", "prune_warmup_epochs", "prune_interval"):
            if not _is_int(opt_section[key]) or opt_section[key] < 1:
                fail(f"optimization.{key}", "doit être un entier positif")
        seeds = opt_section["robustness_seeds"]
        if (not isinstance(seeds, list) or not seeds
                or any(not _is_int(s) or s < 0 for s in seeds)):
            fail("optimization.robustness_seeds", "doit être une liste non vide de graines")
        space = opt_section["search_space"]
        if not isinstance(space, dict):
            fail("optimization.search_space", "doit être un mapping")
        for key in ("hidden", "latent_dim", "dropout", "learning_rate",
                    "weight_decay", "batch_size", "modality_dropout"):
            values = space.get(key)
            if (not isinstance(values, list) or not values
                    or any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in values)):
                fail(f"optimization.search_space.{key}", "doit être une liste non vide de nombres")
        for key in ("learning_rate", "weight_decay"):
            if any(v <= 0 for v in space[key]):
                fail(f"optimization.search_space.{key}", "doit contenir des valeurs strictement positives")
        for key in ("dropout", "modality_dropout"):
            if any(not 0 <= v < 1 for v in space[key]):
                fail(f"optimization.search_space.{key}", "doit être compris dans [0, 1)")
    return cfg


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else ROOT / "configs" / "params.yaml"
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    try:
        with cfg_path.open(encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ValueError(f"YAML invalide dans {cfg_path}: {exc}") from exc
    validate_config(cfg, str(cfg_path))
    cfg["_config_path"] = str(cfg_path)
    return cfg


def get(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def path_of(cfg: dict[str, Any], dotted: str) -> Path:
    value = get(cfg, dotted)
    if value is None:
        raise KeyError(f"Chemin absent de la configuration : {dotted}")
    path = Path(value)
    return path if path.is_absolute() else ROOT / path
