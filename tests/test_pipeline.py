import csv

import pytest

pytest.importorskip("rasterio", reason="pipeline sample nécessite les dépendances géospatiales")

from src.config import path_of  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def test_sample_pipeline_builds_all_artifacts(sample_cfg, sample_run):
    processed = path_of(sample_cfg, "paths.processed")
    reports = path_of(sample_cfg, "paths.reports")

    assert _rows(processed / "dataset.csv")
    assert _rows(processed / "train.csv")
    assert _rows(processed / "val.csv")
    assert _rows(processed / "test.csv")
    assert (reports / "quality_raw.json").exists()
    assert (reports / "coverage.json").exists()
    assert (reports / "pipeline_stats.json").exists()
    assert (reports / "data_card.md").exists()
    assert (reports / "quality_report.html").exists()
    assert (reports / "fusion_forward.json").exists()

    stats = sample_run
    assert stats["tabular"]["rows"] == 6
    assert stats["align"]["rows"] == 6
    assert stats["split"]["sizes"] == {"train": 2, "val": 2, "test": 2}


def test_manifest_is_written(sample_cfg):
    manifests = path_of(sample_cfg, "paths.manifests")
    files = list(manifests.glob("*.json"))
    assert files
    content = files[-1].read_text(encoding="utf-8")
    assert '"status": "success"' in content
    assert '"git_commit"' in content


def test_targeted_stage_does_not_generate_reports(sample_cfg, sample_run, monkeypatch):
    import src.pipeline as pipeline_module

    def unexpected_report(*args, **kwargs):
        raise AssertionError("un ciblage d'étape ne doit pas générer les rapports globaux")

    monkeypatch.setattr(pipeline_module, "generate_reports", unexpected_report)
    status, payload = run_pipeline(
        sample_cfg, ["intermodal"], offline=True, write_run_metadata=False
    )
    assert status == "success", payload
