import csv
from pathlib import Path

import pytest

from src.config import path_of
from src.errors import QualityGateError
from src.validation.checks import check_tabular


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


def test_tabular_passes_on_clean_data(sample_cfg, sample_run):
    result = check_tabular(sample_cfg)
    assert result["rows"] == 12
    assert result["duplicates"] == 0


def test_duplicates_are_blocking(sample_cfg, tmp_path):
    cfg = load_config_copy(sample_cfg, tmp_path)
    _write_tabular(tmp_path / "tabular.csv", [_row(), _row()])
    with pytest.raises(QualityGateError, match="doublon"):
        check_tabular(cfg)


def test_missing_values_above_threshold_are_blocking(sample_cfg, tmp_path):
    cfg = load_config_copy(sample_cfg, tmp_path)
    rows = [_row(year=2000 + index, rain=None) for index in range(5)]
    _write_tabular(tmp_path / "tabular.csv", rows)
    with pytest.raises(QualityGateError, match="manquantes"):
        check_tabular(cfg)


def load_config_copy(cfg, tmp_path):
    clone = {key: value for key, value in cfg.items()}
    clone["paths"] = dict(cfg["paths"])
    clone["paths"]["interim"] = str(tmp_path)
    return clone
