import csv
import shutil
from pathlib import Path

import pytest

from src.config import load_config, path_of
from src.errors import QualityGateError
from src.ingestion.tabular import ingest_tabular
from src.validation.checks import check_images, check_intermodal, check_tabular


def _write_tabular(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _row(year: int = 2013, rain=None):
    return {
        "Area": "Tunisia", "Item": "Maize", "Year": year, "yield_hg_ha": 30000,
        "rain_mm": rain, "pesticides_t": 120, "avg_temp": 18.5,
    }


def test_tabular_passes_on_clean_data(tmp_path):
    cfg = load_config_copy(load_config("configs/params.sample.yaml"), tmp_path)
    _write_tabular(tmp_path / "tabular.csv", [_row(rain=400)])
    result = check_tabular(cfg)
    assert result["rows"] == 1
    assert result["duplicates"] == 0


def test_tabular_ingestion_reports_missing_sources(tmp_path):
    cfg = load_config("configs/params.sample.yaml")
    cfg = {**cfg, "paths": dict(cfg["paths"])}
    cfg["paths"]["raw_tabular"] = str(tmp_path / "missing")
    cfg["paths"]["interim"] = str(tmp_path / "interim")
    with pytest.raises(QualityGateError, match="Fichiers tabulaires sources absents"):
        ingest_tabular(cfg)


def test_duplicates_are_blocking(tmp_path):
    cfg = load_config_copy(load_config("configs/params.sample.yaml"), tmp_path)
    _write_tabular(tmp_path / "tabular.csv", [_row(rain=400), _row(rain=400)])
    with pytest.raises(QualityGateError, match="doublon"):
        check_tabular(cfg)


def test_missing_values_above_threshold_are_blocking(tmp_path):
    cfg = load_config_copy(load_config("configs/params.sample.yaml"), tmp_path)
    rows = [_row(year=2008 + index, rain=None) for index in range(5)]
    _write_tabular(tmp_path / "tabular.csv", rows)
    with pytest.raises(QualityGateError, match="manquantes"):
        check_tabular(cfg)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("yield_hg_ha", "nan", "non finie"),
        ("avg_temp", "inf", "non finie"),
        ("rain_mm", "pluie", "non numérique"),
        ("pesticides_t", -1, "négative impossible"),
        ("Year", "2013.5", "Année tabulaire invalide"),
    ],
)
def test_invalid_numeric_values_are_blocking(tmp_path, column, value, message):
    cfg = load_config_copy(load_config("configs/params.sample.yaml"), tmp_path)
    row = _row(rain=400)
    row[column] = value
    _write_tabular(tmp_path / "tabular.csv", [row])
    with pytest.raises(QualityGateError, match=message):
        check_tabular(cfg)


def test_missing_sentinel_band_is_blocking(sample_cfg, sample_run, tmp_path):
    cfg = copy_config(sample_cfg)
    cfg["paths"]["raw_images"] = str(tmp_path / "sentinel")
    shutil.copytree(path_of(sample_cfg, "paths.raw_images"), Path(cfg["paths"]["raw_images"]))
    next(Path(cfg["paths"]["raw_images"]).glob("*_SCL.tif")).unlink()
    with pytest.raises(QualityGateError, match="incompatibles pour SCL"):
        check_images(cfg)


def test_scl_geometry_mismatch_is_blocking(sample_cfg, sample_run, tmp_path):
    rasterio = pytest.importorskip("rasterio", reason="validation raster nécessite rasterio")
    from rasterio import Affine

    cfg = copy_config(sample_cfg)
    raw = tmp_path / "sentinel"
    cfg["paths"]["raw_images"] = str(raw)
    shutil.copytree(path_of(sample_cfg, "paths.raw_images"), raw)
    scl_path = next(raw.glob("*_SCL.tif"))
    with rasterio.open(scl_path) as src:
        profile = src.profile.copy()
        data = src.read(1)
    profile["transform"] = profile["transform"] * Affine.translation(50, 0)
    with rasterio.open(scl_path, "w", **profile) as dst:
        dst.write(data, 1)
    with pytest.raises(QualityGateError, match="Emprise géométrique SCL/B04"):
        check_images(cfg)


def _intermodal_cfg(processed: Path):
    return {
        "paths": {"processed": str(processed)},
        "tabular": {"year_min": 1990, "year_max": 2023},
        "alignment": {"image_region": "Tunisia"},
        "fusion": {
            "target": "yield_hg_ha",
            "image_features": ["ndvi_mean", "ndvi_median", "ndvi_p10", "ndvi_p90", "ndvi_std", "frac_ndvi_gt", "masked_ratio"],
            "tabular_features": ["rain_mm", "pesticides_t", "avg_temp"],
        },
    }


def _intermodal_row():
    return {
        "Area": "Tunisia", "Item": "Maize", "Year": 2012, "yield_hg_ha": 30000,
        "ndvi_mean": 0.5, "ndvi_median": 0.5, "ndvi_p10": 0.2, "ndvi_p90": 0.8,
        "ndvi_std": 0.1, "frac_ndvi_gt": 0.4, "masked_ratio": 0.1,
        "rain_mm": 400, "pesticides_t": 10, "avg_temp": 18,
    }


def _write_dataset(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_intermodal_duplicate_key_is_blocking(tmp_path):
    row = _intermodal_row()
    _write_dataset(tmp_path / "dataset.csv", [row, row])
    cfg = _intermodal_cfg(tmp_path)
    with pytest.raises(QualityGateError, match="Doublon intermodal"):
        check_intermodal(cfg)


def test_intermodal_target_must_be_finite(tmp_path):
    row = _intermodal_row()
    row["yield_hg_ha"] = "inf"
    _write_dataset(tmp_path / "dataset.csv", [row])
    cfg = _intermodal_cfg(tmp_path)
    with pytest.raises(QualityGateError, match="non finie"):
        check_intermodal(cfg)


def test_intermodal_area_must_match_image_support(tmp_path):
    row = _intermodal_row()
    row["Area"] = "Other Area"
    _write_dataset(tmp_path / "dataset.csv", [row])
    cfg = _intermodal_cfg(tmp_path)
    with pytest.raises(QualityGateError, match="Zone cible incohérente"):
        check_intermodal(cfg)

def load_config_copy(cfg, tmp_path):
    clone = {key: value for key, value in cfg.items()}
    clone["paths"] = dict(cfg["paths"])
    clone["paths"]["interim"] = str(tmp_path)
    return clone


def copy_config(cfg):
    return {**cfg, "paths": dict(cfg["paths"])}
