import ast
from pathlib import Path

import pytest
import yaml

from src.config import get, load_config, path_of, validate_config


def test_real_config_is_consistent():
    cfg = load_config("configs/params.yaml")
    assert get(cfg, "stac.bands") == ["B04", "B08", "SCL"]
    assert get(cfg, "alignment.image_region") == "multi_region"
    assert isinstance(get(cfg, "regions"), dict) and "Tunisia" in get(cfg, "regions")
    assert get(cfg, "fusion.target") == "yield_hg_ha"
    assert len(get(cfg, "stac.bbox")) == 4
    sample = load_config("configs/params.sample.yaml")
    assert get(sample, "alignment.image_region") == "Tunisia"  # valeur technique de fixture uniquement


def test_paths_are_absolute_and_inside_project():
    cfg = load_config("configs/params.sample.yaml")
    path = path_of(cfg, "paths.raw_images")
    assert path.is_absolute()
    assert path.name == "sentinel"


def test_missing_key_raises():
    cfg = load_config("configs/params.sample.yaml")
    with pytest.raises(KeyError):
        path_of(cfg, "paths.does_not_exist")


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("project", "seed", True, "project.seed"),
        ("project", "seed", -1, "project.seed"),
        ("stac", "bands", ["B04", {}], "stac.bands"),
        ("stac", "max_cloud", 101, "stac.max_cloud"),
        ("stac", "bbox", [10, 37, 9, 38], "stac.bbox"),
        ("ingest", "workers", 0, "ingest.workers"),
        ("quality", "max_masked_ratio", 1.2, "quality.max_masked_ratio"),
        ("split", "strategy", "random", "split.strategy"),
    ],
)
def test_invalid_config_values_are_rejected(section, key, value, message):
    import copy

    cfg = copy.deepcopy(load_config("configs/params.sample.yaml"))
    cfg[section][key] = value
    with pytest.raises(ValueError, match=message.replace(".", r"\.")):
        validate_config(cfg)


def test_invalid_yaml_is_reported(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text("project: [unterminated", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML invalide"):
        load_config(path)


def test_temporal_config_requires_explicit_chronological_year_sets():
    import copy

    cfg = copy.deepcopy(load_config("configs/params.sample.yaml"))
    cfg["split"]["val_years"] = [2011]
    cfg["split"]["test_years"] = [2010, 2013]
    with pytest.raises(ValueError, match="strictement chronologiques"):
        validate_config(cfg)

    cfg = copy.deepcopy(load_config("configs/params.sample.yaml"))
    del cfg["split"]["train_years"]
    with pytest.raises(ValueError, match="train_years"):
        validate_config(cfg)


def test_dvc_stages_match_python_pipeline_contract():
    pipeline_tree = ast.parse(Path("src/pipeline.py").read_text(encoding="utf-8"))
    step_assignment = next(
        node for node in pipeline_tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "ALL_STEPS" for target in node.targets)
    )
    python_steps = [item.value for item in step_assignment.value.elts]
    dvc = yaml.safe_load(Path("dvc.yaml").read_text(encoding="utf-8"))
    assert list(dvc["stages"]) == python_steps
    for name, stage in dvc["stages"].items():
        assert f"--steps {name} --stage-only" in stage["cmd"]
        assert f"reports/stage_stats/{name}.json" in stage["outs"]
        assert f"manifests/stages/{name}.json" in stage["outs"]

    split_stage = dvc["stages"]["split"]
    split_params = {
        parameter
        for entry in split_stage["params"]
        for parameters in entry.values()
        for parameter in parameters
    }
    assert split_params == {
        "paths.processed", "split.strategy", "split.train_years",
        "split.val_years", "split.test_years",
        "split.min_train_rows", "split.min_val_rows",
        "split.min_test_rows", "split.min_rows_per_year",
    }
    assert {
        "src/alignment", "src/validation", "src/config.py", "src/pipeline.py",
        "data/processed/dataset.csv",
    } <= set(split_stage["deps"])
    assert {
        "data/processed/train.csv", "data/processed/val.csv", "data/processed/test.csv",
    } <= set(split_stage["outs"])

    # DVC must preserve the same quality gates as the sequential Python runner.
    stages = dvc["stages"]
    assert python_steps.index("validate") < python_steps.index("align")
    assert "reports/stage_stats/validate.json" in stages["validate"]["outs"]
    assert "reports/stage_stats/validate.json" in stages["align"]["deps"]
    assert python_steps.index("intermodal") < python_steps.index("split")
    assert "reports/stage_stats/intermodal.json" in stages["intermodal"]["outs"]
    assert "reports/stage_stats/intermodal.json" in stages["split"]["deps"]
