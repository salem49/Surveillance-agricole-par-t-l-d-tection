import json

import numpy as np
import pytest

from src.evaluation import aggregate


def _make_data(n_obs=6, seeds=(42, 43, 44), region_count=None, years=("2023", "2024")):
    targets = np.linspace(100.0, 200.0, n_obs)
    regions = [f"R{(i // len(years)) % (region_count or n_obs)}" for i in range(n_obs)]
    sample_ids = [f"{regions[i]}|Wheat|{years[i % len(years)]}" for i in range(n_obs)]
    data = {model: {} for model in aggregate.MODELS}
    for model in aggregate.MODELS:
        for seed in seeds:
            offsets = {
                "image_only": 12.0,
                "tabular_only": 8.0,
                "simple_fusion": 5.0,
                "selected_fusion": 2.0,
            }
            spread = 0.5 * (seed - seeds[0])
            predictions = targets + offsets[model] + spread + 0.1 * np.arange(n_obs)
            data[model][seed] = {
                "mae": float(np.mean(np.abs(targets - predictions))),
                "rmse": float(np.sqrt(np.mean(np.square(targets - predictions)))),
                "r2": 0.5,
                "sample_id": sample_ids,
                "region": regions,
                "year": [years[i % len(years)] for i in range(n_obs)],
                "target": targets,
                "prediction": predictions,
            }
    return data


def test_build_panel_groups_by_sample_id_and_checks_target_alignment():
    data = _make_data(n_obs=4)
    panel = aggregate.build_panel(data)
    assert len(panel) == 4
    first = next(iter(panel.values()))
    assert set(first["predictions"]) == set(aggregate.MODELS)
    assert set(first["predictions"]["selected_fusion"]) == {42, 43, 44}
    assert first["target"] == pytest.approx(100.0)

    data["image_only"][42]["target"] = data["image_only"][42]["target"] + 1.0
    with pytest.raises(ValueError, match="Cible incohérente"):
        aggregate.build_panel(data)


def test_wilcoxon_pairs_40_observations_averaged_over_seeds():
    data = _make_data(n_obs=40, region_count=20)
    panel = aggregate.build_panel(data)
    seeds = aggregate.common_seeds(panel)
    ids = aggregate.paired_ids(panel, seeds)
    assert seeds == [42, 43, 44]
    assert len(ids) == 40

    pairwise = aggregate.pairwise_wilcoxon(panel, seeds)
    assert len(pairwise) == 6
    for row in pairwise.values():
        assert row["n_pairs"] == 40
        assert row["n_seeds_averaged"] == 3
        assert row["unit"] == "observation"

    selected = pairwise["tabular_only_vs_selected_fusion"]
    assert selected["mean_difference"] == pytest.approx(6.0)
    assert selected["significant_5pct"] is True
    assert aggregate.significance(pairwise, "tabular_only")["selected_fusion"]["n_pairs"] == 40


def test_bootstrap_keeps_all_seeds_of_an_observation_together():
    errors = np.array([[1.0, 1.0, 1.0], [2.0, 8.0, 20.0], [3.0, 3.0, 3.0], [4.0, 4.0, 4.0]])
    squared = np.square(errors)
    targets = np.array([10.0, 20.0, 30.0, 40.0])
    groups = np.array([[i] for i in range(4)])
    ci_one_seed = aggregate._bootstrap_ci_values(
        errors[:, :1], squared[:, :1], targets, groups, "mae", 7
    )
    ci_three_seeds = aggregate._bootstrap_ci_values(errors, squared, targets, groups, "mae", 7)
    assert ci_one_seed is not None and ci_three_seeds is not None
    assert ci_three_seeds[1] > ci_one_seed[1]
    assert ci_three_seeds == aggregate._bootstrap_ci_values(errors, squared, targets, groups, "mae", 7)


def test_cluster_detection_prefers_region_over_year():
    data = _make_data(n_obs=40, region_count=20)
    clusters = aggregate.detect_clusters(aggregate.build_panel(data))
    assert clusters["n_observations"] == 40
    assert clusters["by_region"]["n_groups"] == 20
    assert clusters["by_region"]["reliable_for_bootstrap"] is True
    assert clusters["by_year"]["n_groups"] == 2
    assert clusters["by_year"]["reliable_for_bootstrap"] is False
    assert clusters["recommended_unit"] == "region"
    assert aggregate.resolve_bootstrap_unit("auto", clusters) == "region"


def test_bootstrap_cis_expose_observation_and_cluster_units(tmp_path):
    data = _make_data(n_obs=40, region_count=20)
    panel = aggregate.build_panel(data)
    clusters = aggregate.detect_clusters(panel)
    seeds = aggregate.common_seeds(panel)
    ids = aggregate.paired_ids(panel, seeds)
    cis = aggregate.bootstrap_cis(panel, ids, seeds, clusters)
    assert set(cis) == {"observation", "region", "year"}
    for unit in cis:
        for model in aggregate.MODELS:
            assert set(cis[unit][model]) == set(aggregate.METRICS)
            for metric in aggregate.METRICS:
                low, high = cis[unit][model][metric]
                assert low <= high
    assert cis["observation"]["selected_fusion"]["mae"] != cis["region"]["selected_fusion"]["mae"]

    summary = tmp_path / "evaluation_summary.json"
    summary.write_text(json.dumps({
        "models": {m: {str(s): {"both": {"MAE": r["mae"], "RMSE": r["rmse"], "R2": r["r2"]}}
                       for s, r in rows.items()} for m, rows in data.items()},
        "predictions": {m: {str(s): {"both": {"sample_id": r["sample_id"], "region": r["region"],
                                              "year": r["year"], "target": r["target"].tolist(),
                                              "prediction": r["prediction"].tolist()}}
                            for s, r in rows.items()} for m, rows in data.items()},
    }), encoding="utf-8")
    assert len(aggregate.collect_from_summary(summary)["selected_fusion"]) == 3
    out_json, out_md = tmp_path / "partie_e.json", tmp_path / "partie_e.md"
    assert aggregate.main(["--summary", str(summary), "--out-json", str(out_json),
                           "--out-md", str(out_md)]) == 0
    result = json.loads(out_json.read_text(encoding="utf-8"))
    assert result["bootstrap"]["unit"] == "region"
    assert result["bootstrap"]["n_observations"] == 40
    assert result["bootstrap"]["seeds_kept_together"] is True
    assert all(v["n_pairs"] == 40 for v in result["wilcoxon_pairwise"].values())
    md = out_md.read_text(encoding="utf-8")
    assert "40 observations appariées" in md
    assert "bootstrap `region`" in md
