"""Collecte des données tabulaires récentes (OWID blé + NASA POWER).

Remplit data/raw/tabular/wheat_yields.csv et data/raw/tabular/nasa_power.csv
pour les régions et années configurées dans configs/params.yaml.
"""

from __future__ import annotations

import calendar
import csv
import io
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import get, load_config, path_of  # noqa: E402
from src.logging_utils import get_logger  # noqa: E402

OWID_WHEAT_URL = (
    "https://ourworldindata.org/grapher/wheat-yields.csv"
    "?v=1&csvType=full&useColumnShortNames=true"
)
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/monthly/point"
FILL_VALUE = -999.0
REQUEST_TIMEOUT = (10, 120)


def _year_range(cfg: dict) -> tuple[int, int]:
    """Return and validate the inclusive collection period."""
    year_min = int(get(cfg, "tabular.year_min"))
    year_max = int(get(cfg, "tabular.year_max"))
    if year_min < 1981 or year_min > year_max:
        raise ValueError(
            "tabular.year_min/year_max doit être une période valide; "
            "NASA POWER Monthly commence en 1981"
        )
    return year_min, year_max


def _season_months(cfg: dict) -> list[int]:
    season = get(cfg, "stac.season", "03-01/06-30")
    start_str, end_str = season.split("/", 1)
    m_start = int(start_str.split("-")[0])
    m_end = int(end_str.split("-")[0])
    if not 1 <= m_start <= m_end <= 12:
        raise ValueError("stac.season doit définir des mois dans l'ordre entre 01 et 12")
    return list(range(m_start, m_end + 1))


def fetch_wheat_yields(cfg: dict, out_path: Path) -> int:
    log = get_logger()
    regions = get(cfg, "regions")
    if not regions:
        raise ValueError("Section 'regions' requise dans la configuration")
    year_min, year_max = _year_range(cfg)
    crop = get(cfg, "tabular.crop", "Wheat")

    resp = requests.get(OWID_WHEAT_URL, timeout=30)
    resp.raise_for_status()
    reader = csv.DictReader(io.StringIO(resp.text))
    required_columns = {"entity", "year", "wheat_yield"}
    if not required_columns.issubset(reader.fieldnames or set()):
        raise ValueError(
            "Réponse OWID invalide : colonnes attendues "
            f"{sorted(required_columns)}, reçues {reader.fieldnames}"
        )

    rows: list[dict[str, object]] = []
    target_areas = set(regions.keys())
    for row in reader:
        area = (row.get("entity") or "").strip()
        if area not in target_areas:
            continue
        try:
            year = int(row["year"])
            yield_t_ha = float(row["wheat_yield"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (year_min <= year <= year_max):
            continue
        rows.append({
            "Area": area,
            "Item": crop,
            "Year": year,
            "Unit": "hg/ha",
            "Value": round(yield_t_ha * 10000.0, 2),
        })

    rows.sort(key=lambda r: (str(r["Area"]), int(r["Year"])))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["Area", "Item", "Year", "Unit", "Value"])
        writer.writeheader()
        writer.writerows(rows)
    if not rows:
        raise ValueError(
            "OWID n'a fourni aucune observation pour les régions et années configurées"
        )
    log.info("Rendements blé OWID écrits : %d lignes -> %s", len(rows), out_path)
    return len(rows)


def fetch_nasa_power(cfg: dict, out_path: Path) -> int:
    log = get_logger()
    regions = get(cfg, "regions")
    if not regions:
        raise ValueError("Section 'regions' requise dans la configuration")
    year_min, year_max = _year_range(cfg)
    months = _season_months(cfg)

    session = requests.Session()
    rows: list[dict[str, object]] = []
    for area, bbox in regions.items():
        west, south, east, north = bbox
        lon = round((west + east) / 2.0, 4)
        lat = round((south + north) / 2.0, 4)
        resp = session.get(
            NASA_POWER_URL,
            params={
                "parameters": "T2M,PRECTOTCORR,GWETTOP,ALLSKY_SFC_SW_DWN",
                "community": "AG",
                "longitude": lon,
                "latitude": lat,
                "start": year_min,
                "end": year_max,
                "format": "JSON",
            },
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        try:
            params = resp.json()["properties"]["parameter"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Réponse NASA POWER invalide pour {area}") from exc

        for year in range(year_min, year_max + 1):
            rain_total = 0.0
            temps, wets, rads = [], [], []
            valid = True
            for m in months:
                key = f"{year}{m:02d}"
                pr = float(params["PRECTOTCORR"].get(key, FILL_VALUE))
                t2m = float(params["T2M"].get(key, FILL_VALUE))
                wet = float(params["GWETTOP"].get(key, FILL_VALUE))
                rad = float(params["ALLSKY_SFC_SW_DWN"].get(key, FILL_VALUE))
                if any(v <= FILL_VALUE + 1.0 for v in (pr, t2m, wet, rad)):
                    valid = False
                    break
                days = calendar.monthrange(year, m)[1]
                rain_total += pr * days
                temps.append(t2m)
                wets.append(wet)
                rads.append(rad)
            if not valid:
                log.warning("Données NASA POWER incomplètes pour %s %d", area, year)
                continue
            rows.append({
                "Area": area,
                "Year": year,
                "Latitude": lat,
                "Longitude": lon,
                "rain_mm": round(rain_total, 2),
                "avg_temp": round(sum(temps) / len(temps), 2),
                "soil_wetness": round(sum(wets) / len(wets), 4),
                "solar_rad": round(sum(rads) / len(rads), 2),
            })
        log.info("NASA POWER collecté : %s (lat=%.3f, lon=%.3f)", area, lat, lon)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "Area", "Year", "Latitude", "Longitude",
                "rain_mm", "avg_temp", "soil_wetness", "solar_rad",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    if not rows:
        raise ValueError(
            "NASA POWER n'a fourni aucune observation pour les régions et années configurées"
        )
    log.info("Météo/sol NASA POWER écrites : %d lignes -> %s", len(rows), out_path)
    return len(rows)


def main() -> int:
    cfg = load_config()
    raw_tabular = path_of(cfg, "paths.raw_tabular")
    n_yields = fetch_wheat_yields(cfg, raw_tabular / "wheat_yields.csv")
    n_weather = fetch_nasa_power(cfg, raw_tabular / "nasa_power.csv")
    print(f"Collecte terminée : {n_yields} rendements, {n_weather} météo/sol NASA POWER.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
