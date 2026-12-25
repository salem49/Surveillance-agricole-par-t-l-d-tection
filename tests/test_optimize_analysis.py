import copy
import json
import shutil
from pathlib import Path

from src.config import load_config
from src.training import optimize_analysis as analysis


def test_analysis_is_validation_only_and_reports_5_seeds(monkeypatch, tmp_path):
    real_reports = Path("reports")
    shutil.copy(real_reports / "optimization_summary.json", tmp_path / "optimization_summary.json")
    shutil.copy(real_reports / "optimization_trials.csv", tmp_path / "optimization_trials.csv")
    (tmp_path / "stage_stats").mkdir()
    shutil.copy(real_reports / "stage_stats" / "intermodal.json",
                tmp_path / "stage_stats" / "intermodal.json")

    cfg = copy.deepcopy(load_config("configs/params.yaml"))
    cfg["paths"]["reports"] = str(tmp_path)
    cfg["training"]["tracking_uri"] = f"sqlite:///{tmp_path / 'mlflow.db'}"
    real_open = Path.open
    opened_test = []

    def guarded_open(self, *args, **kwargs):
        if Path(self).name == "test.csv":
            opened_test.append(str(self))
            raise AssertionError("test.csv ne doit pas être lu pendant l'analyse")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)

    payload = analysis.analyze(cfg)
    assert opened_test == []
    assert payload["validation_only"] is True and payload["test_set_used"] is False
    assert payload["final_model_selected"] is False
    assert payload["seeds"] == [42, 43, 44, 45, 46]
    assert set(payload["evaluation_seeds_5"]) == set(cfg["optimization"]["variants"])
    assert all(
        data["n_seeds"] == 5 and len(data["scenarios"]["both"]["values"]) == 5
        for data in payload["evaluation_seeds_5"].values()
    )
    assert set(payload["importance"]["mean_across_variants"]) == set(cfg["optimization"]["search_space"])
    assert payload["importance"]["top_drivers"][0] == "learning_rate"
    assert all(h["n_trials"] == 30 for h in payload["history"].values())
    assert set(payload["sensitivity"]["selected_fusion"]) == {
        "latent_dim", "dropout", "learning_rate", "weight_decay", "batch_size", "modality_dropout"
    }
    assert payload["search_space"]["n_hyperparameters_per_variant"] == 6
    assert (tmp_path / "optimization_analysis.json").is_file()
    assert (tmp_path / "optimization_analysis.md").is_file()
    assert json.loads((tmp_path / "optimization_analysis.json").read_text(encoding="utf-8"))["test_set_used"] is False
