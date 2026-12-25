import copy
import csv

import numpy as np
import pytest
import torch

from src.config import load_config, path_of
from src.errors import QualityGateError
from src.evaluation.engine import summarize_seeds
from src.training.data import MultimodalCSVDataset, Standardizer
from src.training.engine import VARIANTS, train
from src.training.models import build_model


@pytest.mark.parametrize("variant", VARIANTS)
def test_each_model_has_finite_forward_and_gradients(variant):
    model = build_model(variant, 7, 3, hidden=8, latent=4, dropout=0.0)
    image = torch.randn(3, 7, requires_grad=True)
    tabular = torch.randn(3, 3, requires_grad=True)
    mask = torch.tensor([[1., 1.], [0., 1.], [1., 0.]])
    output = model(image, tabular, mask)
    assert output.shape == (3,)
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_csv_dataset_supports_a_fully_missing_modality_but_not_partial_values(tmp_path):
    path = tmp_path / "rows.csv"
    fields = ["i1", "i2", "t1", "y"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow({"i1": 1, "i2": 2, "t1": 3, "y": 5})
        writer.writerow({"i1": "", "i2": "", "t1": 4, "y": 6})
    dataset = MultimodalCSVDataset(path, ["i1", "i2"], ["t1"], "y")
    assert dataset[0]["mask"].tolist() == [1., 1.]
    assert dataset[1]["mask"].tolist() == [0., 1.]
    assert dataset[1]["image"].tolist() == [0., 0.]
    with path.open("a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fields).writerow({"i1": 7, "i2": "", "t1": 8, "y": 9})
    with pytest.raises(ValueError, match="partiellement manquante"):
        MultimodalCSVDataset(path, ["i1", "i2"], ["t1"], "y")


def test_scaler_uses_only_supplied_training_values():
    scaler = Standardizer().fit(np.array([[1., 10.], [3., 20.]], dtype=np.float32))
    result = scaler.transform(np.array([[2., 15.]], dtype=np.float32))
    assert result.ravel() == pytest.approx([0., 0.])


def test_undefined_seed_metric_stays_null_in_aggregate():
    assert summarize_seeds([]) == {"mean": None, "std": None}
    assert summarize_seeds([2.0]) == {"mean": 2.0, "std": None}
    assert summarize_seeds([1.0, 3.0])["mean"] == pytest.approx(2.0)
    assert summarize_seeds([1.0, 3.0])["std"] == pytest.approx(np.sqrt(2.0))


def test_real_profile_training_is_blocked_until_data_approval():
    cfg = copy.deepcopy(load_config("configs/params.yaml"))
    assert cfg["training"]["scientific_data_approved"] is True
    cfg["training"]["scientific_data_approved"] = False
    with pytest.raises(QualityGateError, match="scientific_data_approved"):
        train(cfg)


def test_synthetic_smoke_training_and_evaluation_are_labeled(tmp_path):
    import json
    from src.config import get
    from src.evaluation.engine import evaluate

    cfg = copy.deepcopy(load_config("configs/params.sample.yaml"))
    root = (path_of(cfg, "paths.processed").parent / "training_smoke").resolve()
    root.mkdir(parents=True, exist_ok=True)
    cfg["paths"]["processed"] = str(root / "processed")
    cfg["paths"]["reports"] = str(root / "reports")
    cfg["training"]["epochs"] = 2
    cfg["training"]["seeds"] = [42]
    processed = path_of(cfg, "paths.processed")
    processed.mkdir(parents=True, exist_ok=True)
    image_cols = get(cfg, "fusion.image_features")
    tab_cols = get(cfg, "fusion.tabular_features")
    target = get(cfg, "fusion.target")
    header = ["Area", "Item", "Year", target, *image_cols, *tab_cols]
    for split, years in (("train", [2008, 2009, 2010, 2011]), ("val", [2012, 2013]), ("test", [2014, 2015])):
        with (processed / f"{split}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=header)
            writer.writeheader()
            for i, year in enumerate(years):
                writer.writerow({"Area": "fixture", "Item": "fixture", "Year": year, target: 100 + i * 3 + year,
                                 **{name: float(i + j) for j, name in enumerate(image_cols)},
                                 **{name: float(i * 2 + j) for j, name in enumerate(tab_cols)}})
    gate = path_of(cfg, "paths.reports") / "stage_stats" / "intermodal.json"
    gate.parent.mkdir(parents=True, exist_ok=True)
    gate.write_text('{"rows":4}', encoding="utf-8")

    training = train(cfg, smoke_test_only=True)
    evaluation = evaluate(cfg, smoke_test_only=True)
    assert training["synthetic_test_only"] is True
    assert training["scientific_evaluation"] is False
    assert {variant["variant"] for variant in training["variants"]} == set(VARIANTS)
    assert training["seeds"] == [42]
    assert evaluation["synthetic_test_only"] is True
    assert evaluation["scientific_evaluation"] is False
    reports = path_of(cfg, "paths.reports")
    metrics_path = reports / "evaluation_summary.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["synthetic_test_only"] is True
    assert set(metrics["models"]) == set(VARIANTS)
    assert set(metrics["models"]["selected_fusion"]["42"]) == {"both", "image_missing", "tabular_missing"}
    predictions_path = reports / "predictions_individual.csv"
    assert predictions_path.is_file()
    assert predictions_path.read_text(encoding="utf-8").splitlines()[0].startswith("model,seed,scenario,row")
    dvc_metrics = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))
    assert dvc_metrics and all(isinstance(value, (float, int)) for value in dvc_metrics.values())


def test_scientific_training_config_requires_three_seeds():
    cfg = copy.deepcopy(load_config("configs/params.sample.yaml"))
    cfg["training"]["scientific_data_approved"] = True
    with pytest.raises(ValueError, match="au moins trois graines"):
        from src.config import validate_config
        validate_config(cfg)
