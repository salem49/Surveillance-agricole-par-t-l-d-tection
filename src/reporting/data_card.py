"""Génération de la fiche de données et du rapport de qualité HTML."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import get, path_of


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def data_card(
    cfg: dict, stats: dict[str, Any], status: str, generated_at: str | None = None,
) -> str:
    ingest = stats.get("ingest", {})
    tabular = stats.get("tabular", {})
    preprocess = stats.get("preprocess", {})
    coverage = stats.get("align", {}).get("coverage", {})
    split = stats.get("split", {})

    tabular_source = get(cfg, "tabular.source", "legacy")
    regions = get(cfg, "regions")
    img_desc = (
        f"Sentinel-2 L2A via STAC ({len(regions)} zones agricoles)"
        if isinstance(regions, dict)
        else "Sentinel-2 L2A via STAC"
    )
    tab_desc = (
        "OWID / FAOSTAT (rendements blé) + NASA POWER (météo & humidité sol)"
        if tabular_source == "owid_nasa_power"
        else "FAOSTAT (rendement, pesticides) + Banque mondiale (pluie, température)"
    )
    tab_license = "CC BY 4.0 / NASA POWER Open" if tabular_source == "owid_nasa_power" else "CC BY 4.0"

    sources = [
        ["Image", img_desc,
         "Copernicus Open Access (libre)", f"{ingest.get('scenes', '?')} scène(s)",
         f"{preprocess.get('year_min', '?')}–{preprocess.get('year_max', '?')}"],
        ["Tabulaire", tab_desc,
         tab_license, f"{tabular.get('rows', '?')} lignes",
         f"{tabular.get('year_min', '?')}–{tabular.get('year_max', '?')}"],
    ]

    quality_rows = [
        ["Lignes tabulaires", tabular.get("rows", "n/a")],
        ["Pays", tabular.get("countries", "n/a")],
        ["Cultures", tabular.get("items", "n/a")],
        ["Doublons (Area, Item, Year)", tabular.get("duplicates", "n/a")],
        ["Taux de valeurs manquantes", json.dumps(tabular.get("missing_ratio", {}))],
        ["NDVI moyen (min–max)", f"{preprocess.get('ndvi_mean_min', 'n/a')} – {preprocess.get('ndvi_mean_max', 'n/a')}"],
        ["Nuages/ombres (max)", preprocess.get("masked_ratio_max", "n/a")],
        ["Part exclue eau/zone sombre", preprocess.get("excluded_ratio_max", "n/a")],
        ["Lignes alignées", coverage.get("matched_rows", "n/a")],
        ["Années alignées", coverage.get("matched_years", "n/a")],
        ["Taille train / val / test", json.dumps(split.get("sizes", {}))],
    ]

    generated = generated_at or datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    return f"""# Fiche de données — {get(cfg, 'project.name')}

Généré le {generated} — statut du pipeline : **{status}**.

## Sources

{_md_table(["Modalité", "Source", "Licence", "Volume", "Période"], sources)}

## Variables

- **Image** : NDVI (indice de végétation) masqué par `SCL`, agrégé sur l'emprise `bbox` :
  moyenne, médiane, p10, p90, écart-type, fraction de pixels > {get(cfg, 'preprocessing.ndvi_gt')}, taux de nuages, part exclue.
- **Tabulaire** : rendement (`hg/ha`), variables météo/sol configurées : `{', '.join(get(cfg, 'fusion.tabular_features', []))}`.
- **Cible** : `{get(cfg, 'fusion.target')}`.

## Prétraitements

1. Sentinel-2 : offset L2A (`DN − {get(cfg, 'preprocessing.boa_offset')}`), masquage des nuages/ombres (SCL {get(cfg, 'preprocessing.scl_bad')}),
   exclusion des classes non agricoles {get(cfg, 'preprocessing.scl_excluded')} (eau, zone sombre),
   recadrage sur l'emprise `bbox`, rééchantillonnage du masque 20 m → 10 m, `NDVI = (B08 − B04) / (B08 + B04)`.
2. Tabulaire : normalisation des noms de colonnes, filtrage `Element = Yield`,
   restriction à {get(cfg, 'tabular.year_min')}–{get(cfg, 'tabular.year_max')}, suppression des lignes incomplètes,
   jointure pluie/température/pesticides sur `(Area, Year)`.
3. Alignement : jointure interne sur `(Area, Year)` ; aucune imputation sur la cible.

## Qualité (dernière exécution)

{_md_table(["Indicateur", "Valeur"], quality_rows)}

## Biais et limites connus

- **Couverture géographique** : {f"{len(regions)} plaines agricoles céréalières" if isinstance(regions, dict) else get(cfg, "alignment.image_region")} (les rendements nationaux restent agrégés à l'échelle du pays alors que l'image et NASA POWER ciblent une plaine agricole représentative).
- **Recouvrement temporel** : images {preprocess.get('year_min', '?')}–{preprocess.get('year_max', '?')}
  vs tableau {tabular.get('year_min', '?')}–{tabular.get('year_max', '?')} ; si l'intersection est vide,
  aucune ligne ne peut être alignée.
- **Granularité** : données restreintes à une culture cible (`{get(cfg, 'tabular.crop', 'multi-cultures')}`) pour éviter la duplication inter-cultures.
- **Nuages** : `eo:cloud_cover` filtre la scène entière, pas la parcelle ; le masque `SCL` corrige au mieux.
- **Offset L2A** : sans soustraction de {get(cfg, 'preprocessing.boa_offset')}, le NDVI est biaisé.

## Versionnement et reproductibilité

- Code : Git. Le pipeline DVC est déclaré dans `dvc.yaml`, mais le dépôt ne contient pas de remote configuré ni de données brutes suivies permettant une récupération distante.
- Paramètres : `{Path(cfg['_config_path']).name}` (aucun chemin ni seuil codé en dur).
- Graine aléatoire : {get(cfg, 'project.seed')}.
"""


def quality_html(cfg: dict, stats: dict[str, Any], status: str) -> str:
    rows = []
    for stage, values in stats.items():
        for key, value in values.items():
            rows.append(
                f"<tr><td>{html.escape(stage)}</td><td>{html.escape(key)}</td>"
                f"<td><code>{html.escape(json.dumps(value, ensure_ascii=False))}</code></td></tr>"
            )
    return f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<title>Rapport de qualité — {html.escape(get(cfg, 'project.name'))}</title>
<style>
body{{font-family:system-ui,sans-serif;margin:2rem;color:#1f2937}}
table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{border:1px solid #d1d5db;padding:6px 8px;text-align:left;vertical-align:top}}
th{{background:#f3f4f6}}code{{font-size:12px}}
.status{{font-weight:600;color:{'#047857' if status == 'success' else '#b91c1c'}}}
</style></head><body>
<h1>Rapport de qualité</h1>
<p>Projet : {html.escape(get(cfg, 'project.name'))} — statut :
<span class="status">{html.escape(status)}</span></p>
<table><thead><tr><th>Étape</th><th>Indicateur</th><th>Valeur</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
</body></html>"""


def generate_reports(
    cfg: dict, stats: dict[str, Any], status: str, generated_at: str | None = None,
) -> dict[str, str]:
    card_path = path_of(cfg, "reporting.data_card")
    html_path = path_of(cfg, "reporting.quality_html")
    stats_path = path_of(cfg, "reporting.stats")
    card_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(data_card(cfg, stats, status, generated_at), encoding="utf-8")
    html_path.write_text(quality_html(cfg, stats, status), encoding="utf-8")
    stats_path.write_text(
        json.dumps({"stages": stats, "status": status}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "data_card": str(card_path),
        "quality_html": str(html_path),
        "stats": str(stats_path),
    }
