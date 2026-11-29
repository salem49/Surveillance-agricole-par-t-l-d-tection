import pytest

from src.alignment.align import join_rows
from src.alignment.split import temporal_split
from src.errors import QualityGateError
from src.validation.checks import check_split


def _tabular(years):
    return [
        {"Area": "Tunisia", "Item": "Maize", "Year": year, "yield_hg_ha": 30000,
         "rain_mm": 400.0, "pesticides_t": 120.0, "avg_temp": 18.0}
        for year in years
    ]


def _images(years):
    return [
        {"area": "Tunisia", "year": year, "ndvi_mean": 0.5, "ndvi_median": 0.52,
         "ndvi_p10": 0.3, "ndvi_p90": 0.7, "ndvi_std": 0.1, "frac_ndvi_gt": 0.6,
         "masked_ratio": 0.05}
        for year in years
    ]


def test_join_on_exact_year():
    merged, coverage = join_rows(_tabular([2012, 2013]), _images([2012, 2013]))
    assert len(merged) == 2
    assert coverage["matched_years"] == [2012, 2013]
    assert merged[0]["ndvi_mean"] == 0.5


def test_no_overlap_raises_quality_gate():
    with pytest.raises(QualityGateError, match="recouvrement"):
        join_rows(_tabular([1990, 1991]), _images([2023]))


def test_temporal_split_has_no_overlap():
    rows = _tabular(range(2008, 2014))
    cfg = {"split": {"val_years": [2010, 2011], "test_years": [2012, 2013]}}
    splits = temporal_split(cfg, rows)
    assert [len(splits[name]) for name in ("train", "val", "test")] == [2, 2, 2]
    result = check_split(cfg, splits)
    assert result["years"]["test"] == [2012, 2013]


def test_leakage_between_splits_is_blocked():
    row = _tabular([2013])[0]
    with pytest.raises(QualityGateError, match="Fuite"):
        check_split({}, {"train": [row], "test": [row]})


def test_empty_split_is_blocked():
    cfg = {"split": {"val_years": [2010], "test_years": [2011]}}
    with pytest.raises(QualityGateError, match="vide"):
        temporal_split(cfg, _tabular([2013]))
