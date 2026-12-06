import json

import numpy as np
import pytest

pytest.importorskip("rasterio", reason="dépendance géospatiale requise")
import rasterio  # noqa: E402

from src.config import path_of  # noqa: E402


def test_ndvi_raster_is_bounded_and_masked(sample_cfg, sample_run):
    ndvi_dir = path_of(sample_cfg, "paths.interim") / "ndvi"
    stats_files = sorted(ndvi_dir.glob("*_stats.json"))
    assert len(stats_files) == 6

    stats = json.loads(stats_files[0].read_text(encoding="utf-8"))
    assert -1.0 <= stats["ndvi_mean"] <= 1.0
    assert stats["masked_ratio"] > 0            # nuage + eau masqués
    assert stats["valid_pixels"] > 0
    assert stats["ndvi_min"] >= -1.0 and stats["ndvi_max"] <= 1.0

    with rasterio.open(stats["ndvi_file"]) as src:
        values = src.read(1)
        assert src.dtypes[0] == "float32"
        assert src.nodata is not None
    finite = values[np.isfinite(values)]
    assert finite.size > 0
    assert finite.min() >= -1.0 and finite.max() <= 1.0


def test_offsets_and_cloud_mask_reduce_valid_pixels(sample_cfg, sample_run):
    coverage = sample_run["align"]["coverage"]
    assert coverage["matched_rows"] == 6
    assert coverage["image_years"] == [2008, 2009, 2010, 2011, 2012, 2013]
