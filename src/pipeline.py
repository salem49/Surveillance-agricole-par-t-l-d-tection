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
from src.training.engine import train as train_models
from src.evaluation.engine import evaluate as evaluate_models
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
    "align", "intermodal", "split", "fusion", "train", "evaluate", "report",
]


def _stage_inputs(cfg: dict, step: str) -> list[Path]:
    config_path = Path(cfg["_config_path"])
    raw_images = path_of(cfg, "paths.raw_images")
    raw_tabular = path_of(cfg, "paths.raw_tabular")
    interim = path_of(cfg, "paths.interim")
    processed = path_of(cfg, "paths.processed")
    if step == "ingest":
        return [config_path]
    if step == "tabular":
        return [config_path, *sorted(raw_tabular.glob("*.csv"))]
    if step == "preprocess":
        return [config_path, *sorted(p for band in ("B04", "B08", "SCL") for p in raw_images.glob(f"*_{band}.tif"))]
    if step == "validate":
        return ([config_path, *sorted(raw_tabular.glob("*.csv")),
                 *sorted(p for band in ("B04", "B08", "SCL") for p in raw_images.glob(f"*_{band}.tif")),
                 *(interim / "tabular.csv",),
                 *sorted((interim / "ndvi").glob("*_stats.json")),
                 *sorted((interim / "ndvi").glob("*_NDVI.tif"))])
    if step == "align":
        return [config_path, interim / "tabular.csv", interim / "ndvi" / "image_features.csv"]
    if step in ("intermodal", "split"):
        return [config_path, processed / "dataset.csv"]
    if step == "fusion":
        return [config_path, processed / "train.csv", processed / "val.csv", processed / "test.csv"]
    if step == "train":
        return [config_path, processed / "train.csv", processed / "val.csv",
                path_of(cfg, "paths.reports") / "stage_stats" / "intermodal.json"]
    if step == "evaluate":
        return [config_path, processed / "test.csv", path_of(cfg, "paths.reports") / "models" / "selected_fusion.pt"]
    if step == "report":
        return [config_path, *sorted(
            path for path in (path_of(cfg, "paths.reports") / "stage_stats").glob("*.json")
            if path.stem != "report"
        )]
    return [config_path]


def _load_stage_stats(cfg: dict) -> dict[str, Any]:
    directory = path_of(cfg, "paths.reports") / "stage_stats"
    values: dict[str, Any] = {}
    if directory.exists():
        for path in sorted(directory.glob("*.json")):
            try:
                values[path.stem] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise QualityGateError(f"Statistiques d'étape invalides ({path}): {exc}") from exc
    return values


def _portable(value: Any) -> Any:
    """Keep cached stage artifacts independent of the local checkout path."""
    if isinstance(value, dict):
        return {key: _portable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_portable(item) for item in value]
    if isinstance(value, str):
        path = Path(value)
        if path.is_absolute():
            try:
                return path.resolve().relative_to(Path(__file__).resolve().parents[1]).as_posix()
            except ValueError:
                return value
    return value


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def run_pipeline(
    cfg: dict, steps: list[str], offline: bool, write_run_metadata: bool = True,
    smoke_test_only: bool = False,
) -> tuple[str, dict[str, Any]]:
    log = get_logger()
    stats = StatsRecorder(path_of(cfg, "reporting.stats"))
    manifest = Manifest(path_of(cfg, "paths.manifests"), cfg["_config_path"])
    for path in sorted({p for step in steps for p in _stage_inputs(cfg, step)}):
        if path.is_file():
            manifest.add_input(path)
    stage_stats_dir = path_of(cfg, "paths.reports") / "stage_stats"
    stage_stats_dir.mkdir(parents=True, exist_ok=True)

    status = "success"
    try:
        for step in steps:
            log.info("=== étape : %s ===", step)
            stage_result_path = stage_stats_dir / f"{step}.json"
            if stage_result_path.exists():
                stage_result_path.unlink()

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
            elif step == "train":
                result = train_models(cfg, smoke_test_only=smoke_test_only)
            elif step == "evaluate":
                result = evaluate_models(cfg, smoke_test_only=smoke_test_only)
            elif step == "report":
                prior_stats = _load_stage_stats(cfg)
                missing_stats = [name for name in ALL_STEPS[:-1] if name not in prior_stats]
                if missing_stats:
                    raise QualityGateError(
                        f"Statistiques d'étapes absentes pour le rapport : {missing_stats}"
                    )
                generated_at = None if write_run_metadata else "déterministe (horodatage conservé dans le manifeste)"
                result = generate_reports(cfg, prior_stats, status, generated_at=generated_at)
            else:
                raise QualityGateError(f"Étape inconnue : {step}")

            portable_result = _portable(result)
            stats.record(step, **result)
            manifest.stage(step, inputs=_stage_inputs(cfg, step), **result)
            (stage_stats_dir / f"{step}.json").write_text(
                json.dumps(portable_result, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            if not write_run_metadata:
                manifest.write_stage(step, _stage_inputs(cfg, step), portable_result)
    except QualityGateError as exc:
        status = "failed"
        log.error("CONTRÔLE QUALITÉ : %s", exc)
        stats.payload["error"] = str(exc)
        manifest.payload["error"] = str(exc)
        failed_result: dict[str, Any] = {"status": "failed", "error": str(exc)}
        coverage_path = path_of(cfg, "paths.reports") / "coverage.json"
        if step == "align" and coverage_path.is_file():
            try:
                failed_result["coverage"] = json.loads(coverage_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as coverage_exc:
                failed_result["coverage_read_error"] = str(coverage_exc)
        stats.record(step, **failed_result)
        manifest.stage(step, inputs=_stage_inputs(cfg, step), **failed_result)
        (stage_stats_dir / f"{step}.json").write_text(
            json.dumps(_portable(failed_result), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if not write_run_metadata and "step" in locals():
            manifest.write_stage(step, _stage_inputs(cfg, step), _portable(failed_result))
    finally:
        full_run = steps == ALL_STEPS
        if full_run and status != "success":
            try:
                report_paths = generate_reports(cfg, _load_stage_stats(cfg), status)
                manifest.payload["report"] = report_paths
            except (OSError, ValueError, QualityGateError) as exc:
                log.warning("Rapport d'échec non généré : %s", exc)
        if write_run_metadata:
            stats.payload["status"] = status
            stats.save()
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
    parser.add_argument(
        "--stage-only", action="store_true",
        help="Mode DVC : ne pas écrire les artefacts globaux de manifeste/statistiques",
    )
    parser.add_argument(
        "--smoke-test-only", action="store_true",
        help="Autorise train/evaluate uniquement avec le profil synthétique de test",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    steps = [step.strip() for step in args.steps.split(",")] if args.steps else ALL_STEPS
    unknown = [step for step in steps if step not in ALL_STEPS]
    if unknown:
        parser.error(f"Étapes inconnues : {unknown}")

    status, _ = run_pipeline(
        cfg, steps, offline=args.offline, write_run_metadata=not args.stage_only,
        smoke_test_only=args.smoke_test_only,
    )
    return 0 if status == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
