import yaml
from src.ingestion.image import _search_region_year, _fetch_band
from src.config import path_of

cfg = yaml.safe_load(open("configs/params.yaml", encoding="utf-8"))
bbox = cfg["regions"]["Germany"]
scene = "LC08_L2SP_194024_20210604_02_T1"
items = _search_region_year(cfg["stac"]["catalog"], cfg["stac"]["collection"],
                            bbox, 2021, cfg["stac"]["season"], 100)
item = next(i for i in items if i.id == scene)
out = path_of(cfg, "paths.raw_images")
for band in cfg["stac"]["bands"]:
    _fetch_band(item, band, out, bbox, "windowed", stem=f"Germany__{scene}", cfg=cfg)
print("OK")
