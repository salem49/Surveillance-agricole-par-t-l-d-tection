"""Génère des fixtures synthétiques techniques : 6 scènes et 4 CSV, sans valeur scientifique."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "raw"
YEARS = range(2008, 2014)
SIZE = 96
HALF = SIZE // 2


def _scene(year: int) -> None:
    rng = np.random.default_rng(year)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    vegetation = (xx > HALF // 2) & (yy < 2 * HALF // 3)
    red = np.where(vegetation, 700, 1250).astype("float32")
    nir = np.where(vegetation, 4300, 1600).astype("float32")
    red += rng.normal(0, 40, (SIZE, SIZE))
    nir += rng.normal(0, 60, (SIZE, SIZE))
    red = np.clip(red, 1, 65535).astype("uint16")
    nir = np.clip(nir, 1, 65535).astype("uint16")

    scl = np.where(vegetation[:HALF, :HALF], 4, 5).astype("uint8")
    scl[5:13, 5:13] = 9                      # nuage
    scl[-10:, :] = 6                          # eau
    profile = {
        "driver": "GTiff", "height": SIZE, "width": SIZE, "count": 1,
        "dtype": "uint16", "crs": "EPSG:32632",
        "transform": from_origin(600000, 4200000, 10, 10),
        "compress": "deflate",
    }
    name = f"S2A_MSIL2A_{year}0629T100031_R122_T32SPG_20140101T000000"
    out = OUT / "sentinel"
    out.mkdir(parents=True, exist_ok=True)
    for band, data in (("B04", red), ("B08", nir)):
        with rasterio.open(out / f"{name}_{band}.tif", "w", **profile) as dst:
            dst.write(data, 1)
    scl_profile = {**profile, "dtype": "uint8", "height": HALF, "width": HALF,
                   "transform": from_origin(600000, 4200000, 20, 20)}
    with rasterio.open(out / f"{name}_SCL.tif", "w", **scl_profile) as dst:
        dst.write(scl, 1)


def _write_csv(path: Path, fieldnames: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(fieldnames)
        writer.writerows(rows)


def _tabular() -> None:
    out = OUT / "tabular"
    yield_header = [
        "Domain Code", "Domain", "Area Code", "Area", "Element Code", "Element",
        "Item Code", "Item", "Year Code", "Year", "Unit", "Value",
    ]
    # One crop per synthetic area-year keeps the fixture from implying that
    # one image feature vector is valid for several crop-specific yield rows.
    items = {"Maize": 56}
    yield_rows = []
    for year in YEARS:
        for name, code in items.items():
            value = 30000 + (year - 2008) * 800 + code
            yield_rows.append(["QC", "Crops", 222, "Tunisia", 5419, "Yield", code, name,
                               year, year, "hg/ha", value])
    _write_csv(out / "yield.csv", yield_header, yield_rows)

    _write_csv(
        out / "rainfall.csv", [" Area", "Year", "average_rain_fall_mm_per_year"],
        [["Tunisia", year, 420 + (year - 2008) * 15] for year in YEARS],
    )
    _write_csv(
        out / "temp.csv", ["year", "country", "avg_temp"],
        [[year, "Tunisia", 18.2 + 0.1 * (year - 2008)] for year in YEARS],
    )
    _write_csv(
        out / "pesticides.csv", ["Domain", "Area", "Element", "Item", "Year", "Unit", "Value"],
        [["Pesticides Use", "Tunisia", "Use", "Pesticides (total)", year,
          "tonnes of active ingredients", 120 + year - 2008] for year in YEARS],
    )


def main() -> None:
    for year in YEARS:
        _scene(year)
    _tabular()
    print(f"Jeu de test généré dans {OUT}")


if __name__ == "__main__":
    main()
