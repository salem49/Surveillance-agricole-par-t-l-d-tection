import csv

from src.config import path_of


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
    assert stats["tabular"]["rows"] == 12
    assert stats["align"]["rows"] == 12
    assert stats["split"]["sizes"] == {"train": 4, "val": 4, "test": 4}


def test_manifest_is_written(sample_cfg):
    manifests = path_of(sample_cfg, "paths.manifests")
    files = list(manifests.glob("*.json"))
    assert files
    content = files[-1].read_text(encoding="utf-8")
    assert '"status": "success"' in content
    assert '"git_commit"' in content
