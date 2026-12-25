from types import SimpleNamespace

import pytest

pytest.importorskip("rasterio", reason="dépendances géospatiales requises")
pytest.importorskip("planetary_computer", reason="dépendances d'ingestion STAC requises")
pytest.importorskip("pystac_client", reason="dépendances d'ingestion STAC requises")

from src.ingestion import image as image_module  # noqa: E402
from src.ingestion.image import (  # noqa: E402
    _existing_scene,
    _overlap_ratio,
    dedupe_items,
    select_items,
)
from src.errors import QualityGateError  # noqa: E402

ROI = [9.5, 36.7, 10.3, 37.1]
NORTH = (9.0, 36.85, 10.0, 37.8)   # tuile 32SPG : recouvre le nord du bbox
SOUTH = (9.4, 35.9, 10.4, 36.9)    # tuile 32SPF : recouvre le sud du bbox
WEST = (7.0, 36.0, 8.0, 37.0)      # tuile 32SNG : hors zone


def make_item(item_id, tile, date, created="2024-01-01T00:00:00Z", cloud=10.0, bbox=NORTH):
    return SimpleNamespace(
        id=item_id,
        properties={
            "s2:mgrs_tile": tile,
            "datetime": f"{date}T10:30:00Z",
            "created": created,
            "eo:cloud_cover": cloud,
        },
        bbox=bbox,
    )


def test_overlap_ratio_ignores_tiles_outside_roi():
    assert _overlap_ratio(NORTH, ROI) > 0.2
    assert _overlap_ratio(WEST, ROI) == 0.0


def test_dedupe_keeps_latest_processing_version():
    old = make_item("S2A_20230629_T32SPG_v1", "32SPG", "2023-06-29",
                    created="2023-07-01T00:00:00Z")
    new = make_item("S2A_20230629_T32SPG_v2", "32SPG", "2023-06-29",
                    created="2024-09-13T00:00:00Z")
    other_day = make_item("S2A_20230612_T32SPG", "32SPG", "2023-06-12")

    kept = dedupe_items([old, new, other_day])

    assert len(kept) == 2
    assert new in kept and old not in kept
    assert other_day in kept


def test_select_items_prefers_date_present_on_most_tiles():
    both = [
        make_item("S2A_0629_T32SPG", "32SPG", "2023-06-29"),
        make_item("S2A_0629_T32SPF", "32SPF", "2023-06-29", bbox=SOUTH),
    ]
    single = [make_item("S2A_0612_T32SPG", "32SPG", "2023-06-12", cloud=1.0)]
    outside = [make_item("S2A_0629_T32SNG", "32SNG", "2023-06-29", bbox=WEST)]

    chosen = select_items(both + single + outside, ROI, max_items=3)

    assert {item.properties["s2:mgrs_tile"] for item in chosen} == {"32SPG", "32SPF"}
    assert all(item.properties["datetime"].startswith("2023-06-29") for item in chosen)


def test_select_items_tie_breaks_on_cloud_cover():
    cloudy = make_item("S2A_0612_T32SPG", "32SPG", "2023-06-12", cloud=18.0)
    clear = make_item("S2A_0629_T32SPF", "32SPF", "2023-06-29", cloud=2.0, bbox=SOUTH)

    chosen = select_items([cloudy, clear], ROI, max_items=1)

    assert len(chosen) == 1
    assert chosen[0].properties["s2:mgrs_tile"] == "32SPF"


def test_existing_scene_matches_tile_and_date_across_item_versions(tmp_path):
    stem = "S2A_MSIL2A_20230629T100031_R122_T32SPG_20240913T220701"
    for band in ("B04", "B08", "SCL"):
        (tmp_path / f"{stem}_{band}.tif").write_bytes(b"x")

    assert _existing_scene(tmp_path, "32SPG", "2023-06-29", ["B04", "B08", "SCL"]) == stem
    assert _existing_scene(tmp_path, "32SPF", "2023-06-29", ["B04", "B08", "SCL"]) is None

    (tmp_path / f"{stem}_SCL.tif").unlink()
    assert _existing_scene(tmp_path, "32SPG", "2023-06-29", ["B04", "B08", "SCL"]) is None


def test_windowed_fetch_has_no_implicit_full_download_fallback(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise QualityGateError("lecture fenêtrée impossible")

    called = []
    monkeypatch.setattr(image_module, "_windowed_download", fail)
    monkeypatch.setattr(image_module, "_download_band", lambda *a, **k: called.append(True))

    with pytest.raises(QualityGateError, match="fenêtrée"):
        image_module._fetch_band(None, "B04", tmp_path, ROI, "windowed")
    assert called == []


def test_signed_band_href_strips_stale_sas_and_refreshes_on_demand(monkeypatch):
    class FakeCache:
        def __init__(self):
            self.clears = 0

        def clear(self):
            self.clears += 1

    cache = FakeCache()
    seen = []
    monkeypatch.setattr(image_module.pc.sas, "TOKEN_CACHE", cache)
    monkeypatch.setattr(image_module.pc, "sign_url", lambda href: seen.append(href) or "https://signed")
    item = SimpleNamespace(assets={"B04": SimpleNamespace(href="https://host/B04.tif?se=old&sig=old")})

    assert image_module._signed_band_href(item, "B04") == "https://signed"
    assert seen == ["https://host/B04.tif"]
    assert cache.clears == 0
    image_module._signed_band_href(item, "B04", refresh=True)
    assert cache.clears == 1
