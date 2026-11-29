import pytest

from src.config import get, load_config, path_of


def test_real_config_is_consistent():
    cfg = load_config("configs/params.yaml")
    assert get(cfg, "stac.bands") == ["B04", "B08", "SCL"]
    assert get(cfg, "alignment.image_region") == "Tunisia"
    assert get(cfg, "fusion.target") == "yield_hg_ha"
    assert len(get(cfg, "stac.bbox")) == 4


def test_paths_are_absolute_and_inside_project():
    cfg = load_config("configs/params.sample.yaml")
    path = path_of(cfg, "paths.raw_images")
    assert path.is_absolute()
    assert path.name == "sentinel"


def test_missing_key_raises():
    cfg = load_config("configs/params.sample.yaml")
    with pytest.raises(KeyError):
        path_of(cfg, "paths.does_not_exist")
