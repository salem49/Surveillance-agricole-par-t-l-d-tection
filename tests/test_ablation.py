import csv
import json
from pathlib import Path

import pytest

from src.config import load_config
from src.training.models import SelectedFusion, build_model
from src import ablation


def test_ablation_specs_change_one_element_and_not_run_are_documented():
    cfg = load_config("configs/params.yaml")
    tuned, opt = ablation.base_config(cfg)
    assert opt["validation_only"] is True and opt["test_set_used"] is False
    assert opt["reference_candidate"] == "selected_fusion"
    specs = ablation.ablation_specs(tuned)
    assert [s["ablation"] for s in specs] == [
        "full", "no_image", "no_tabular", "concat_instead_of_selected", "late_fusion",
        "no_modality_dropout", "frozen_encoders", "no_missing_embeddings",
    ]
    for spec in specs[1:]:
        if spec["model"] in ("tabular_only", "image_only", "simple_fusion"):
            assert spec["overrides"] == {"fusion.hidden": tuned["model.latent_dim"]}
            assert spec["freeze_encoders"] is False and spec["missing_embeddings"] is True
        elif spec["model"] == "late_fusion":
            assert spec["overrides"] == {}
            assert spec["freeze_encoders"] is False and spec["missing_embeddings"] is True
        else:
            changed = dict(spec["overrides"])
            if spec["freeze_encoders"]:
                changed["freeze_encoders"] = True
            if not spec["missing_embeddings"]:
                changed["missing_embeddings"] = False
            assert len(changed) == 1
    assert {item["ablation"] for item in ablation.NOT_RUN} == {"no_auxiliary_losses"}


def test_selected_fusion_ablation_flags():
    model = SelectedFusion(7, 4, 16, 0.1, missing_embeddings=False)
    assert not hasattr(model, "missing_image") and not hasattr(model, "missing_tabular")
    assert build_model("selected_fusion", 7, 4, 16, 16, 0.1, missing_embeddings=True).missing_embeddings is True


def test_summarize_and_wilcoxon_floor():
    rows = []
    for seed in ablation.ABLATION_SEEDS:
        rows.append({"ablation": "full", "seed": seed, "test_mae": 100.0 + seed,
                     "test_rmse": 120.0, "test_r2": 0.7, "val_mae": 90.0})
        rows.append({"ablation": "no_tabular", "seed": seed, "test_mae": 200.0 + seed,
                     "test_rmse": 230.0, "test_r2": 0.4, "val_mae": 180.0})
    table = ablation.summarize(rows)
    assert table["no_tabular"]["delta_vs_full"] == pytest.approx(100.0)
    assert table["no_tabular"]["wilcoxon_p_two_sided"] == ablation.WILCOXON_MIN_TWO_SIDED_P
    md = ablation.to_table_markdown(table, ablation.NOT_RUN)
    assert "0.0625" in md and "no_auxiliary_losses" in md


def test_ablation_deliverables_match_5_seeds_and_preserve_existing_reports():
    reports = Path("reports")
    with (reports / "ablation_runs.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 8 * 5
    assert {int(r["seed"]) for r in rows} == set(ablation.ABLATION_SEEDS)
    assert {r["ablation"] for r in rows} == {
        "full", "no_image", "no_tabular", "concat_instead_of_selected", "late_fusion",
        "no_modality_dropout", "frozen_encoders", "no_missing_embeddings",
    }
    assert all(Path(r["checkpoint"]).is_file() for r in rows)
    summary = json.loads((reports / "ablation_summary.json").read_text(encoding="utf-8"))
    table = summary["table"]
    assert table["full"]["delta_vs_full"] == 0.0
    assert table["full"]["test_mae_mean"] == pytest.approx(8573.1, abs=0.1)
    assert table["no_tabular"]["delta_vs_full"] > 0
    assert table["late_fusion"]["delta_vs_full"] == pytest.approx(-405.2, abs=0.1)
    assert isinstance(summary["append_only"], bool)
    assert summary["seeds"] == list(ablation.ABLATION_SEEDS)
    assert len(summary["rows"]) == 8 * 5
    assert (reports / "ablation_table.md").is_file()
    assert (reports / "ablation_analysis.md").is_file()
    evaluation = json.loads((reports / "evaluation_summary.json").read_text(encoding="utf-8"))
    assert evaluation["seeds"] == [42, 43, 44]
