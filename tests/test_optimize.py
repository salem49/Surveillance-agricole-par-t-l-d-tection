import copy
import csv
import json
from pathlib import Path

import mlflow
import optuna
import pytest

from src.config import get, load_config, validate_config
from src.training import optimize as hpo


def test_optimization_budget_is_comparable_and_guarded():
    cfg = load_config("configs/params.yaml")
    opt = cfg["optimization"]
    assert opt["variants"] == ["image_only", "tabular_only", "simple_fusion", "selected_fusion"]
    assert opt["reference_candidate"] == "selected_fusion"
    assert opt["sampler"] == "tpe"
    assert opt["pruner"] == "median"
    assert opt["n_trials"] == 30
    assert opt["timeout_seconds"] == 900
    assert opt["max_epochs"] == 80
    assert opt["final_model_selected"] is False
    assert set(opt["search_space"]) == {
        "hidden", "latent_dim", "dropout", "learning_rate",
        "weight_decay", "batch_size", "modality_dropout",
    }

    bad = copy.deepcopy(cfg)
    bad["optimization"]["variants"] = ["selected_fusion"]
    with pytest.raises(ValueError, match="optimization.variants"):
        validate_config(bad)

    bad = copy.deepcopy(cfg)
    bad["optimization"]["sampler"] = "random"
    with pytest.raises(ValueError, match="optimization.sampler"):
        validate_config(bad)

    bad = copy.deepcopy(cfg)
    bad["optimization"]["final_model_selected"] = True
    with pytest.raises(ValueError, match="optimization.final_model_selected"):
        validate_config(bad)


@pytest.mark.parametrize("variant", ["image_only", "tabular_only", "simple_fusion", "selected_fusion"])
def test_suggest_params_respects_search_space_and_does_not_mutate_config(variant):
    cfg = load_config("configs/params.sample.yaml")
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
    params = hpo._suggest_params(study.ask(), cfg["optimization"]["search_space"], variant)
    assert len(params) == 6
    assert set(params) == set(hpo.TRIAL_PARAMS) - (
        {"model.latent_dim"} if variant != "selected_fusion" else {"fusion.hidden"}
    )
    expected_arch = "model.latent_dim" if variant == "selected_fusion" else "fusion.hidden"
    assert params[expected_arch] in (
        cfg["optimization"]["search_space"]["latent_dim" if variant == "selected_fusion" else "hidden"]
    )
    assert params["training.batch_size"] in cfg["optimization"]["search_space"]["batch_size"]
    trial_cfg = hpo._trial_cfg(cfg, params, 80, 10)
    assert get(trial_cfg, "training.epochs") == 80
    assert get(trial_cfg, "training.early_stopping_patience") == 10
    assert get(trial_cfg, expected_arch) == params[expected_arch]
    assert cfg["training"]["epochs"] == 1


def test_smoke_optimization_is_tpe_pruned_validation_only_and_tracked(monkeypatch):
    cfg = load_config("configs/params.sample.yaml")
    real_open = Path.open
    opened_test = []

    def guarded_open(self, *args, **kwargs):
        if Path(self).name == "test.csv":
            opened_test.append(str(self))
            raise AssertionError("test.csv ne doit pas être lu pendant l'optimisation")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    captured = []
    real_create_study = optuna.create_study

    def spy_create_study(**kwargs):
        captured.append((kwargs.get("sampler"), kwargs.get("pruner")))
        return real_create_study(**kwargs)

    monkeypatch.setattr(optuna, "create_study", spy_create_study)
    mlflow.set_tracking_uri(get(cfg, "training.tracking_uri"))
    exp = mlflow.get_experiment_by_name(get(cfg, "training.tracking_experiment"))
    before = set(mlflow.search_runs(experiment_ids=[exp.experiment_id])["run_id"])

    payload = hpo.optimize(cfg, smoke_test_only=True)
    assert opened_test == []
    assert len(captured) == 4
    assert all(isinstance(s, optuna.samplers.TPESampler) for s, _ in captured)
    assert all(isinstance(p, optuna.pruners.MedianPruner) for _, p in captured)
    assert payload["comparable_budget"] is True
    assert payload["variants"] == cfg["optimization"]["variants"]
    assert payload["budget"]["n_trials_per_variant"] == cfg["optimization"]["n_trials"]
    assert payload["budget"]["hyperparameters_per_variant"] == 6
    assert payload["n_trials"] == cfg["optimization"]["n_trials"]
    assert payload["n_pruned"] >= 1
    assert payload["sampler"] == "tpe" and payload["pruner"] == "median"
    assert payload["validation_only"] is True and payload["test_set_used"] is False
    assert payload["final_model_selected"] is False
    assert payload["promotion_status"] == "candidate_only"
    assert set(payload["per_variant"]) == set(cfg["optimization"]["variants"])
    assert all(
        item["n_trials"] == cfg["optimization"]["n_trials"] and item["best_val_mae_target_units"] is not None
        for item in payload["per_variant"].values()
    )
    assert payload["robustness"]["validation_only"] is True
    assert set(payload["robustness"]["by_variant"]) == {"baseline", "tuned"}

    reports = Path(cfg["paths"]["reports"])
    summary = json.loads((reports / "optimization_summary.json").read_text(encoding="utf-8"))
    assert summary["n_trials"] == payload["n_trials"]
    with (reports / "optimization_trials.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4 * cfg["optimization"]["n_trials"]
    assert set(row["variant"] for row in rows) == set(cfg["optimization"]["variants"])

    exp = mlflow.get_experiment_by_name(get(cfg, "training.tracking_experiment"))
    runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
    new_runs = runs[~runs["run_id"].isin(before)]
    parents = new_runs[new_runs["tags.stage"] == "hyperparameter_optimization"]
    trials = new_runs[new_runs["tags.optuna_trial_state"].notna()]
    assert len(parents) == 1
    assert len(trials) == 4 * cfg["optimization"]["n_trials"]
    assert (parents["tags.test_set_used"] == "false").all()
    assert (parents["tags.comparable_budget"] == "true").all()
    assert set(trials["tags.test_set_used"]) == {"false"}
    assert set(trials["tags.variant"]) == set(cfg["optimization"]["variants"])
