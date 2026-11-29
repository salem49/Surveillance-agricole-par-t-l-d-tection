"""Pipeline unique : ingestion → validation → prétraitement → alignement → fusion → rapport."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from src.alignment.align import align_modalities
from src.alignment.split import temporal_split, write_splits
from src.config import load_config, path_of
from src.errors import QualityGateError
from src.fusion.early_fusion import run_fusion_check
from src.ingestion.image import ingest_images
from src.ingestion.tabular import ingest_tabular
from src.logging_utils import Manifest, StatsRecorder, get_logger
from src.preprocessing.ndvi import preprocess_images
from src.reporting.data_card import generate_reports
from src.validation.checks import (
    check_intermodal,
    check_split,
    quality_report,
)

ALL_STEPS = [
    "ingest", "tabular", "preprocess", "validate",
    "align", "intermodal", "split", "fusion", "report",
]


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def run_pipeline(cfg: dict, steps: list[str], offline: bool) -> tuple[str, dict[str, Any]]:
    log = get_logger()
    stats = StatsRecorder(path_of(cfg, "paths.reports") / "pipeline_stats.json")
    manifest = Manifest(path_of(cfg, "paths.manifests"), cfg["_config_path"])
    for path in sorted(path_of(cfg, "paths.raw_tabular").glob("*.csv")):
        manifest.add_input(path)
    for path in sorted(path_of(cfg, "paths.raw_images").glob("*_B04.tif")):
        manifest.add_input(path)

    status = "success"
    try:
        for step in steps:
            log.info("=== étape : %s ===", step)

            if step == "ingest":
                result = ingest_images(cfg, offline=offline)
            elif step == "tabular":
                result = ingest_tabular(cfg)
            elif step == "preprocess":
                result = preprocess_images(cfg)
            elif step == "validate":
                result = quality_report(cfg)
                target = path_of(cfg, "paths.reports") / "quality_raw.json"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(
                    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
                )
            elif step == "align":
                result = align_modalities(cfg)
            elif step == "intermodal":
                result = check_intermodal(cfg)
            elif step == "split":
                rows = _read_rows(path_of(cfg, "paths.processed") / "dataset.csv")
                splits = temporal_split(cfg, rows)
                result = check_split(cfg, splits)
                result["outputs"] = write_splits(cfg, splits)
            elif step == "fusion":
                result = run_fusion_check(cfg)
            elif step == "report":
                result = generate_reports(cfg, stats.payload["stages"], status)
            else:
                raise QualityGateError(f"Étape inconnue : {step}")

            stats.record(step, **result)
            manifest.stage(step, **result)
    except QualityGateError as exc:
        status = "failed"
        log.error("CONTRÔLE QUALITÉ : %s", exc)
        stats.payload["error"] = str(exc)
        manifest.payload["error"] = str(exc)
    finally:
        stats.save()
        try:
            report_paths = generate_reports(cfg, stats.payload["stages"], status)
            manifest.payload["report"] = report_paths
        except (OSError, ValueError) as exc:
            log.warning("Rapport non généré : %s", exc)
        manifest_path = manifest.finish(status)
        log.info("Manifeste : %s", manifest_path)
        log.info("Statut du pipeline : %s", status)

    return status, stats.payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pipeline données Tâche 3")
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument(
        "--steps", default=None,
        help=f"Étapes séparées par des virgules parmi {', '.join(ALL_STEPS)}",
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="Ne pas interroger STAC : réutiliser les images présentes",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    steps = [step.strip() for step in args.steps.split(",")] if args.steps else ALL_STEPS
    unknown = [step for step in steps if step not in ALL_STEPS]
    if unknown:
        parser.error(f"Étapes inconnues : {unknown}")

    status, _ = run_pipeline(cfg, steps, offline=args.offline)
    return 0 if status == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
