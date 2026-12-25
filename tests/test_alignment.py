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
    with pytest.raises(QualityGateError, match="correspondance"):
        join_rows(_tabular([1990, 1991]), _images([2023]))


def test_local_image_area_does_not_match_national_target_area():
    images = _images([2012])
    images[0]["area"] = "Tunis_bbox"
    with pytest.raises(QualityGateError, match="correspondance"):
        join_rows(_tabular([2012]), images)


def test_area_year_image_features_are_not_duplicated_across_crops():
    rows = _tabular([2012])
    second_crop = dict(rows[0], Item="Wheat")
    with pytest.raises(QualityGateError, match="refus de les dupliquer"):
        join_rows([rows[0], second_crop], _images([2012]))


def test_temporal_split_has_no_overlap():
    rows = _tabular(range(2008, 2014))
    cfg = {"split": {"train_years": [2008, 2009], "val_years": [2010, 2011], "test_years": [2012, 2013]}}
    splits = temporal_split(cfg, rows)
    assert [len(splits[name]) for name in ("train", "val", "test")] == [2, 2, 2]
    result = check_split(cfg, splits)
    assert result["years"]["test"] == [2012, 2013]
    assert result["missing_configured_years"] == {"train": [], "val": [], "test": []}


def test_leakage_between_splits_is_blocked():
    row = _tabular([2013])[0]
    with pytest.raises(QualityGateError, match="plusieurs partitions"):
        check_split({}, {"train": [row], "val": _tabular([2012]), "test": [row]})


def test_duplicate_key_within_one_partition_has_precise_error():
    row = _tabular([2013])[0]
    with pytest.raises(QualityGateError, match="Clé dupliquée dans l'ensemble train"):
        check_split({}, {"train": [row, dict(row)], "val": _tabular([2012]), "test": _tabular([2011])})


def test_check_split_rejects_year_overlap_and_nonchronological_sets():
    train_row = _tabular([2010])[0]
    validation_row = dict(train_row, Item="Wheat")
    with pytest.raises(QualityGateError, match="Années partagées entre train et val"):
        check_split({"split": {}}, {
            "train": [train_row], "val": [validation_row], "test": _tabular([2011]),
        })

    with pytest.raises(QualityGateError, match="train < validation < test"):
        check_split({"split": {}}, {
            "train": _tabular([2009]), "val": _tabular([2011]), "test": _tabular([2010]),
        })


def _multi_country_crop_rows():
    rows = []
    for year in (2000, 2002, 2003):
        for area in ("Country-A", "Country-B"):
            for crop in ("Maize", "Wheat"):
                if (area, crop, year) == ("Country-B", "Maize", 2002):
                    continue  # une combinaison pays-culture peut manquer sans inventer de ligne
                rows.append({
                    "Area": area, "Item": crop, "Year": year,
                    "yield_hg_ha": 30000, "rain_mm": 400.0,
                    "pesticides_t": 120.0, "avg_temp": 18.0,
                })
    return rows


def test_multi_country_crop_split_reports_absent_year_without_synthesizing_rows():
    rows = _multi_country_crop_rows()
    cfg = {"split": {"train_years": [2000, 2001], "val_years": [2002], "test_years": [2003]}}

    splits = temporal_split(cfg, rows)
    stats = check_split(cfg, splits)

    assert {row["Area"] for row in splits["train"]} == {"Country-A", "Country-B"}
    assert {row["Item"] for row in splits["train"]} == {"Maize", "Wheat"}
    assert {row["Area"] for row in splits["val"]} == {"Country-A", "Country-B"}
    assert {row["Item"] for row in splits["val"]} == {"Maize", "Wheat"}
    assert not any(
        row["Area"] == "Country-B" and row["Item"] == "Maize" and row["Year"] == 2002
        for row in splits["val"]
    )
    assert stats["missing_configured_years"] == {"train": [2001], "val": [], "test": []}
    assert sum(map(len, splits.values())) == len(rows)
    assert {(r["Area"], r["Item"], r["Year"]) for part in splits.values() for r in part} == {
        (r["Area"], r["Item"], r["Year"]) for r in rows
    }


def test_empty_partition_is_blocked_even_when_configured_years_are_absent():
    cfg = {"split": {"train_years": [2000], "val_years": [2002], "test_years": [2003]}}
    rows = [row for row in _multi_country_crop_rows() if row["Year"] != 2000]
    with pytest.raises(QualityGateError, match="Partition.*sans observation réelle"):
        temporal_split(cfg, rows)


def test_check_split_reports_configured_but_absent_years():
    cfg = {"split": {"train_years": [2000, 2001], "val_years": [2002], "test_years": [2003]}}
    rows = _multi_country_crop_rows()
    stats = check_split(cfg, temporal_split(cfg, rows))
    assert stats["missing_configured_years"]["train"] == [2001]


def test_configured_year_gap_is_reported_but_does_not_block_split():
    cfg = {"split": {"train_years": [2008, 2009], "val_years": [2010], "test_years": [2011]}}
    rows = _tabular([2008, 2010, 2011])  # 2009 absente partout
    splits = temporal_split(cfg, rows)
    stats = check_split(cfg, splits)
    assert stats["missing_configured_years"] == {"train": [2009], "val": [], "test": []}
    assert sum(map(len, splits.values())) == len(rows)


def test_temporal_split_rejects_unconfigured_past_intermediate_and_future_years():
    cfg = {"split": {"train_years": [2008, 2009], "val_years": [2010], "test_years": [2011]}}
    for unexpected_year in (2007, 2012, 2023):
        with pytest.raises(QualityGateError, match="non affectées explicitement"):
            temporal_split(cfg, _tabular([2008, 2009, 2010, 2011, unexpected_year]))


def test_check_split_rejects_year_assigned_to_the_wrong_partition():
    cfg = {"split": {"train_years": [2008, 2009], "val_years": [2010], "test_years": [2011]}}
    with pytest.raises(QualityGateError, match=r"affectée à train mais configurée pour \['val'\]"):
        check_split(cfg, {
            "train": _tabular([2010]), "val": _tabular([2009]), "test": _tabular([2011]),
        })


def test_check_split_rejects_present_year_missing_from_all_configured_sets():
    cfg = {"split": {"train_years": [2008, 2009], "val_years": [2010], "test_years": [2011]}}
    with pytest.raises(QualityGateError, match="Année présente mais non configurée : 2012"):
        check_split(cfg, {
            "train": _tabular([2012]), "val": _tabular([2010]), "test": _tabular([2011]),
        })


def test_temporal_split_rejects_configured_year_overlap_and_nonchronological_periods():
    rows = _tabular([2008, 2009, 2010, 2011])
    overlapping = {"split": {"train_years": [2008, 2009], "val_years": [2009, 2010], "test_years": [2011]}}
    with pytest.raises(QualityGateError, match="plusieurs ensembles"):
        temporal_split(overlapping, rows)

    nonchronological = {"split": {"train_years": [2008, 2010], "val_years": [2009], "test_years": [2011]}}
    with pytest.raises(QualityGateError, match="strictement ordonnées"):
        temporal_split(nonchronological, rows)


def _multiple_rows(years, count):
    return [
        {"Area": f"Area{i}", "Item": "Wheat", "Year": year,
         "yield_hg_ha": 10000.0 + i, "rain_mm": 400.0,
         "pesticides_t": 100.0, "avg_temp": 18.0}
        for year in years for i in range(count)
    ]


def test_check_split_enforces_scientific_size_and_per_year_minima():
    cfg = {"split": {
        "train_years": [2008], "val_years": [2009, 2010], "test_years": [2011],
        "min_train_rows": 3, "min_val_rows": 2, "min_test_rows": 2,
        "min_rows_per_year": 2,
    }}
    splits = {
        "train": _multiple_rows([2008], 3),
        "val": _multiple_rows([2009], 1) + _multiple_rows([2010], 1),
        "test": _multiple_rows([2011], 2),
    }
    too_small = dict(splits, train=_multiple_rows([2008], 2))
    with pytest.raises(QualityGateError, match="seuil scientifique"):
        check_split(cfg, too_small)

    with pytest.raises(QualityGateError, match="années sous le seuil"):
        check_split(cfg, splits)

    dense = dict(splits, val=_multiple_rows([2009], 2) + _multiple_rows([2010], 2))
    result = check_split(cfg, dense)
    assert result["sizes"] == {"train": 3, "val": 4, "test": 2}
    assert result["per_year"]["train"] == {2008: 3}
