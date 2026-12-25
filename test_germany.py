import json, yaml, rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from src.ingestion.image import _search_region_year, _covers_roi, _signed_band_href

cfg = yaml.safe_load(open("configs/params.yaml", encoding="utf-8"))
bbox = cfg["regions"]["Germany"]
rejected = json.load(open("reports/rejected_scenes.json"))["scenes"]
items = _search_region_year(cfg["stac"]["catalog"], cfg["stac"]["collection"],
                            bbox, 2021, cfg["stac"]["season"], 100)

for item in items:
    if not item.id.startswith(("LC08", "LC09")) or not _covers_roi(item, bbox):
        continue
    with rasterio.open(_signed_band_href(item, "SCL", cfg=cfg)) as src:
        window = from_bounds(*transform_bounds("EPSG:4326", src.crs, *bbox), transform=src.transform)
        qa = src.read(1, window=window, boundless=True, fill_value=1)
    masked = ((qa & 191) != 0).mean()
    print(item.id, f"masque={masked:.0%}", "REJETEE" if f"Germany__{item.id}" in rejected else "")