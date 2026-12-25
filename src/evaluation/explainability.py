"""Explicabilité multimodale et évaluation des explications (Tâche 5, Partie E).

1. E.1 Contribution des modalités :
   - Valeurs de Shapley exactes au niveau des modalités (4 coalitions : ∅, {I}, {T}, {I,T}) ;
   - Analyse des interactions via projection EMAP (Hessel & Lee, 2020) sur N×N paires ;
   - Répartition des contributions par macro-région et par tertile de rendement.
2. E.2 Explications à l'intérieur de chaque modalité :
   - Integrated Gradients (Sundararajan et al., 2017) avec contrôle de complétude ;
   - Valeurs de Shapley exactes (ExactSHAP sur 2^D coalitions) + importance par permutation.
3. E.3 Évaluation des explications :
   - Fidélité : courbes de suppression et d'insertion vs ordre aléatoire ;
   - Cohérence : sanity check par randomisation en cascade des poids (Adebayo et al., 2018) ;
   - Galerie commentée d'exemples bien et mal prédits.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

from src.config import get, load_config, path_of
from src.errors import QualityGateError
from src.fusion.metrics import mae
from src.training.data import MultimodalCSVDataset
from src.training.engine import _guard, _seed
from src.training.models import build_model

MEDITERRANEAN_NORTH_AFRICA = {
    "Algeria", "Egypt", "Greece", "Italy", "Morocco", "Spain", "Tunisia", "Turkey",
}


def _load_model(ckpt_path: Path, variant: str, device: str) -> tuple[torch.nn.Module, dict]:
    if not ckpt_path.is_file():
        raise QualityGateError(f"Checkpoint absent pour XAI : {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(
        variant, ckpt["n_image"], ckpt["n_tabular"],
        ckpt["hidden"], ckpt["latent"], ckpt["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def _scale_inputs(ckpt: dict, test: MultimodalCSVDataset) -> tuple[np.ndarray, np.ndarray]:
    x_img = ((test.image - ckpt["image_mean"]) / ckpt["image_scale"]).astype(np.float32)
    x_tab = ((test.tabular - ckpt["tabular_mean"]) / ckpt["tabular_scale"]).astype(np.float32)
    return x_img, x_tab


def _predict_scaled(model: torch.nn.Module, ckpt: dict, x_img: np.ndarray,
                    x_tab: np.ndarray, mask: np.ndarray, device: str) -> np.ndarray:
    with torch.no_grad():
        pred = model(
            torch.from_numpy(x_img).to(device),
            torch.from_numpy(x_tab).to(device),
            torch.from_numpy(mask.astype(np.float32)).to(device),
        ).cpu().numpy()
    return (pred * ckpt["target_scale"] + ckpt["target_mean"]).astype(float)


def modality_shapley(model: torch.nn.Module, ckpt: dict, x_img: np.ndarray,
                     x_tab: np.ndarray, test: MultimodalCSVDataset, device: str) -> dict:
    """Exact Shapley values for M=2 modalities over {∅, {I}, {T}, {I,T}}."""
    n = len(test)
    zeros_i = np.zeros_like(x_img, dtype=np.float32)
    zeros_t = np.zeros_like(x_tab, dtype=np.float32)
    v_00 = _predict_scaled(model, ckpt, zeros_i, zeros_t, np.zeros((n, 2), dtype=np.float32), device)
    v_10 = _predict_scaled(model, ckpt, x_img, zeros_t, np.tile([1.0, 0.0], (n, 1)).astype(np.float32), device)
    v_01 = _predict_scaled(model, ckpt, zeros_i, x_tab, np.tile([0.0, 1.0], (n, 1)).astype(np.float32), device)
    v_11 = _predict_scaled(model, ckpt, x_img, x_tab, test.masks.copy(), device)

    phi_img = 0.5 * ((v_10 - v_00) + (v_11 - v_01))
    phi_tab = 0.5 * ((v_01 - v_00) + (v_11 - v_10))
    abs_i = float(np.mean(np.abs(phi_img)))
    abs_t = float(np.mean(np.abs(phi_tab)))
    denom = (abs_i + abs_t) or 1.0

    subgroups: dict[str, list[int]] = {}
    targets = test.targets.astype(float)
    q33, q67 = np.quantile(targets, [1.0 / 3.0, 2.0 / 3.0]) if n >= 3 else (targets.min(), targets.max())
    for idx, key in enumerate(test.keys):
        area = str(key.get("Area", ""))
        macro = "Méditerranée / Afrique du Nord" if area in MEDITERRANEAN_NORTH_AFRICA else "Europe tempérée / continentale"
        subgroups.setdefault(macro, []).append(idx)
        tertile = "Rendement faible" if targets[idx] <= q33 else ("Rendement moyen" if targets[idx] <= q67 else "Rendement élevé")
        subgroups.setdefault(tertile, []).append(idx)

    by_subgroup = {}
    for label, indices in sorted(subgroups.items()):
        si = float(np.mean(np.abs(phi_img[indices])))
        st = float(np.mean(np.abs(phi_tab[indices])))
        s_den = (si + st) or 1.0
        by_subgroup[label] = {
            "n": len(indices),
            "mean_abs_phi_image": si,
            "mean_abs_phi_tabular": st,
            "share_image_pct": 100.0 * si / s_den,
            "share_tabular_pct": 100.0 * st / s_den,
            "mae": mae(targets[indices], v_11[indices]),
        }

    return {
        "v_empty": float(v_00[0]),
        "phi_image": phi_img.tolist(),
        "phi_tabular": phi_tab.tolist(),
        "v_10": v_10.tolist(),
        "v_01": v_01.tolist(),
        "v_11": v_11.tolist(),
        "mean_abs_phi_image": abs_i,
        "mean_abs_phi_tabular": abs_t,
        "share_image_pct": 100.0 * abs_i / denom,
        "share_tabular_pct": 100.0 * abs_t / denom,
        "by_subgroup": by_subgroup,
    }


def emap_interaction_analysis(model: torch.nn.Module, ckpt: dict, x_img: np.ndarray,
                              x_tab: np.ndarray, target: np.ndarray, device: str) -> dict:
    """Exact EMAP projection (Hessel & Lee, 2020) over all (image_i, tabular_j) pairs."""
    n = len(target)
    img_grid = np.repeat(x_img, n, axis=0)
    tab_grid = np.tile(x_tab, (n, 1))
    mask_grid = np.ones((n * n, 2), dtype=np.float32)
    grid_pred = _predict_scaled(model, ckpt, img_grid, tab_grid, mask_grid, device).reshape(n, n)

    mu = float(np.mean(grid_pred))
    alpha = np.mean(grid_pred, axis=1, keepdims=True) - mu
    beta = np.mean(grid_pred, axis=0, keepdims=True) - mu
    additive_grid = mu + alpha + beta
    interaction_grid = grid_pred - additive_grid

    total_var = float(np.var(grid_pred)) or 1.0
    add_var = float(np.var(additive_grid))
    inter_var = float(np.var(interaction_grid))
    diag_orig = np.diag(grid_pred)
    diag_emap = np.diag(additive_grid)

    return {
        "n_pairs": n * n,
        "additive_variance_share": add_var / total_var,
        "interaction_variance_share": inter_var / total_var,
        "mae_original": mae(target, diag_orig),
        "mae_emap_additive": mae(target, diag_emap),
        "mae_delta_emap_minus_orig": mae(target, diag_emap) - mae(target, diag_orig),
        "mean_abs_interaction_term": float(np.mean(np.abs(np.diag(interaction_grid)))),
        "max_abs_interaction_term": float(np.max(np.abs(np.diag(interaction_grid)))),
    }


def integrated_gradients(model: torch.nn.Module, ckpt: dict, x_img: np.ndarray,
                         x_tab: np.ndarray, mask: np.ndarray, device: str,
                         steps: int = 64) -> dict:
    """Exact Integrated Gradients (Sundararajan et al., 2017) from zero standardized baseline."""
    xi = torch.from_numpy(x_img).to(device)
    xt = torch.from_numpy(x_tab).to(device)
    mk = torch.from_numpy(mask.astype(np.float32)).to(device)
    alphas = torch.linspace(0.0, 1.0, steps + 1, device=device)[1:]

    grad_i_acc = torch.zeros_like(xi)
    grad_t_acc = torch.zeros_like(xt)
    for alpha in alphas:
        si = (alpha * xi).detach().requires_grad_(True)
        st = (alpha * xt).detach().requires_grad_(True)
        out = model(si, st, mk).sum()
        gi, gt = torch.autograd.grad(out, (si, st))
        grad_i_acc += gi.detach()
        grad_t_acc += gt.detach()

    ig_img = (xi * (grad_i_acc / steps) * ckpt["target_scale"]).cpu().numpy()
    ig_tab = (xt * (grad_t_acc / steps) * ckpt["target_scale"]).cpu().numpy()

    with torch.no_grad():
        f_x = model(xi, xt, mk).cpu().numpy() * ckpt["target_scale"] + ckpt["target_mean"]
        f_0 = model(torch.zeros_like(xi), torch.zeros_like(xt), mk).cpu().numpy() * ckpt["target_scale"] + ckpt["target_mean"]
    completeness_err = np.abs((ig_img.sum(axis=1) + ig_tab.sum(axis=1)) - (f_x - f_0))

    return {
        "ig_image": ig_img,
        "ig_tabular": ig_tab,
        "mean_abs_completeness_error": float(np.mean(completeness_err)),
    }


def exact_feature_shapley(model: torch.nn.Module, ckpt: dict, x_img: np.ndarray,
                          x_tab: np.ndarray, mask: np.ndarray, device: str) -> np.ndarray:
    """Exact Shapley values across all D = n_img + n_tab features (2^D vectorized)."""
    n, d_i = x_img.shape
    d_t = x_tab.shape[1]
    d = d_i + d_t
    if d > 14:
        raise ValueError(f"Trop de variables ({d}) pour Shapley exact")
    n_subsets = 1 << d
    bits = ((np.arange(n_subsets, dtype=np.int32)[:, None] >> np.arange(d)) & 1).astype(np.float32)
    sizes = bits.sum(axis=1).astype(int)
    fact = np.array([math.factorial(k) for k in range(d + 1)], dtype=np.float64)
    total_fact = fact[d]

    img_bits = bits[:, :d_i]
    tab_bits = bits[:, d_i:]
    shap_values = np.zeros((n, d), dtype=np.float64)
    for row_idx in range(n):
        img_batch = img_bits * x_img[row_idx: row_idx + 1]
        tab_batch = tab_bits * x_tab[row_idx: row_idx + 1]
        row_mask = np.repeat(mask[row_idx: row_idx + 1], n_subsets, axis=0)
        preds = _predict_scaled(model, ckpt, img_batch, tab_batch, row_mask, device)
        for feat in range(d):
            bit = 1 << feat
            without = np.where((np.arange(n_subsets) & bit) == 0)[0]
            with_feat = without | bit
            s_sizes = sizes[without]
            weights = fact[s_sizes] * fact[d - s_sizes - 1] / total_fact
            shap_values[row_idx, feat] = float(np.sum(weights * (preds[with_feat] - preds[without])))
    return shap_values


def permutation_importance(model: torch.nn.Module, ckpt: dict, x_img: np.ndarray,
                           x_tab: np.ndarray, mask: np.ndarray, target: np.ndarray,
                           feature_names: list[str], device: str, n_repeats: int = 20) -> dict:
    base_pred = _predict_scaled(model, ckpt, x_img, x_tab, mask, device)
    base_mae = mae(target, base_pred)
    d_i = x_img.shape[1]
    rng = np.random.default_rng(42)
    out = {}
    for idx, name in enumerate(feature_names):
        deltas = []
        for _ in range(n_repeats):
            perm = rng.permutation(len(target))
            xi = x_img.copy()
            xt = x_tab.copy()
            if idx < d_i:
                xi[:, idx] = xi[perm, idx]
            else:
                xt[:, idx - d_i] = xt[perm, idx - d_i]
            p_mae = mae(target, _predict_scaled(model, ckpt, xi, xt, mask, device))
            deltas.append(p_mae - base_mae)
        out[name] = {
            "delta_mae_mean": float(np.mean(deltas)),
            "delta_mae_std": float(np.std(deltas, ddof=1)) if n_repeats > 1 else 0.0,
        }
    return out


def fidelity_curves(model: torch.nn.Module, ckpt: dict, x_img: np.ndarray,
                    x_tab: np.ndarray, mask: np.ndarray, target: np.ndarray,
                    attributions: np.ndarray, device: str, n_random: int = 20) -> dict:
    """Deletion & Insertion fidelity curves (ranked by |attribution| vs random order)."""
    n, d = attributions.shape
    d_i = x_img.shape[1]
    order_desc = np.argsort(-np.abs(attributions), axis=1)

    def eval_deletion(order_mat: np.ndarray) -> list[float]:
        maes = []
        for k in range(d + 1):
            xi = x_img.copy()
            xt = x_tab.copy()
            if k > 0:
                for r in range(n):
                    for feat in order_mat[r, :k]:
                        if feat < d_i:
                            xi[r, feat] = 0.0
                        else:
                            xt[r, feat - d_i] = 0.0
            maes.append(mae(target, _predict_scaled(model, ckpt, xi, xt, mask, device)))
        return maes

    def eval_insertion(order_mat: np.ndarray) -> list[float]:
        maes = []
        for k in range(d + 1):
            xi = np.zeros_like(x_img)
            xt = np.zeros_like(x_tab)
            if k > 0:
                for r in range(n):
                    for feat in order_mat[r, :k]:
                        if feat < d_i:
                            xi[r, feat] = x_img[r, feat]
                        else:
                            xt[r, feat - d_i] = x_tab[r, feat - d_i]
            maes.append(mae(target, _predict_scaled(model, ckpt, xi, xt, mask, device)))
        return maes

    del_attr = eval_deletion(order_desc)
    ins_attr = eval_insertion(order_desc)

    rng = np.random.default_rng(77)
    del_rand_runs = []
    ins_rand_runs = []
    for _ in range(n_random):
        rand_order = np.array([rng.permutation(d) for _ in range(n)])
        del_rand_runs.append(eval_deletion(rand_order))
        ins_rand_runs.append(eval_insertion(rand_order))
    del_rand = np.mean(del_rand_runs, axis=0).tolist()
    ins_rand = np.mean(ins_rand_runs, axis=0).tolist()

    return {
        "steps_k": list(range(d + 1)),
        "deletion_mae_attribution": del_attr,
        "deletion_mae_random": del_rand,
        "deletion_mean_gap_vs_random": float(np.mean(np.asarray(del_attr) - np.asarray(del_rand))),
        "insertion_mae_attribution": ins_attr,
        "insertion_mae_random": ins_rand,
        "insertion_mean_gap_vs_random": float(np.mean(np.asarray(ins_rand) - np.asarray(ins_attr))),
        "faithful": bool(
            np.mean(np.asarray(del_attr) - np.asarray(del_rand)) > 0
            and np.mean(np.asarray(ins_rand) - np.asarray(ins_attr)) > 0
        ),
    }


def sanity_check_randomization(model: torch.nn.Module, ckpt: dict, x_img: np.ndarray,
                               x_tab: np.ndarray, mask: np.ndarray,
                               base_ig: np.ndarray, device: str) -> dict:
    """Cascading randomization sanity check (Adebayo et al., 2018)."""
    results = {}
    for stage, reset_all in (("head_only", False), ("full_model", True)):
        corrupted = copy.deepcopy(model).to(device)
        torch.manual_seed(999 if not reset_all else 1001)
        for name, module in corrupted.named_modules():
            if not reset_all and not name.startswith("head"):
                continue
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
        ig_corr = integrated_gradients(corrupted, ckpt, x_img, x_tab, mask, device)
        corr_vec = np.concatenate([ig_corr["ig_image"], ig_corr["ig_tabular"]], axis=1)

        spearman_rhos = []
        cosines = []
        for a, b in zip(base_ig, corr_vec):
            if np.std(a) > 1e-12 and np.std(b) > 1e-12:
                rho = stats.spearmanr(a, b).statistic
                if np.isfinite(rho):
                    spearman_rhos.append(float(rho))
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na > 1e-12 and nb > 1e-12:
                cosines.append(float(np.dot(a, b) / (na * nb)))
        results[stage] = {
            "mean_spearman_rank_corr": float(np.mean(spearman_rhos)) if spearman_rhos else 0.0,
            "mean_cosine_similarity": float(np.mean(cosines)) if cosines else 0.0,
            "explanation_changed": bool((np.mean(np.abs(spearman_rhos)) if spearman_rhos else 0.0) < 0.7),
        }
    return results


def _build_gallery(test: MultimodalCSVDataset, mod_shap: dict, ig_all: np.ndarray,
                   shap_all: np.ndarray, feature_names: list[str]) -> dict:
    preds = np.asarray(mod_shap["v_11"], dtype=float)
    targets = test.targets.astype(float)
    errors = np.abs(targets - preds)
    order = np.argsort(errors)
    best_idx = order[: min(3, len(order))].tolist()
    worst_idx = order[::-1][: min(3, len(order))].tolist()

    def describe(idx: int) -> dict:
        key = test.keys[idx]
        ig_row = ig_all[idx]
        sh_row = shap_all[idx]
        top_ig = sorted(
            [(feature_names[j], float(ig_row[j])) for j in range(len(feature_names))],
            key=lambda kv: abs(kv[1]), reverse=True,
        )[:3]
        top_sh = sorted(
            [(feature_names[j], float(sh_row[j])) for j in range(len(feature_names))],
            key=lambda kv: abs(kv[1]), reverse=True,
        )[:3]
        return {
            "sample_id": f"{key['Area']}|{key['Item']}|{key['Year']}",
            "target": float(targets[idx]),
            "prediction": float(preds[idx]),
            "abs_error": float(errors[idx]),
            "phi_image": float(mod_shap["phi_image"][idx]),
            "phi_tabular": float(mod_shap["phi_tabular"][idx]),
            "top_integrated_gradients": [{"feature": f, "value": v} for f, v in top_ig],
            "top_exact_shap": [{"feature": f, "value": v} for f, v in top_sh],
        }

    return {
        "best_predictions": [describe(i) for i in best_idx],
        "worst_predictions": [describe(i) for i in worst_idx],
    }


def run_explainability(cfg: dict, smoke_test_only: bool = False) -> dict:
    _guard(cfg, smoke_test_only)
    reports = path_of(cfg, "paths.reports")
    processed = path_of(cfg, "paths.processed")
    seeds = [int(s) for s in get(cfg, "training.seeds")]
    image_features = list(get(cfg, "fusion.image_features"))
    tabular_features = list(get(cfg, "fusion.tabular_features"))
    feature_names = image_features + tabular_features
    device = get(cfg, "training.device")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    _seed(seeds[0])
    test = MultimodalCSVDataset(
        processed / "test.csv", image_features, tabular_features, get(cfg, "fusion.target")
    )

    per_seed_summary = {}
    ref_artifacts: dict = {}
    for idx, seed in enumerate(seeds):
        ckpt_path = reports / "models" / f"seed_{seed}" / "selected_fusion.pt"
        model, ckpt = _load_model(ckpt_path, "selected_fusion", device)
        x_img, x_tab = _scale_inputs(ckpt, test)
        mod_shap = modality_shapley(model, ckpt, x_img, x_tab, test, device)
        emap = emap_interaction_analysis(model, ckpt, x_img, x_tab, test.targets.astype(float), device)
        per_seed_summary[str(seed)] = {
            "share_image_pct": mod_shap["share_image_pct"],
            "share_tabular_pct": mod_shap["share_tabular_pct"],
            "emap_additive_variance_share": emap["additive_variance_share"],
            "emap_interaction_variance_share": emap["interaction_variance_share"],
        }
        if idx == 0:
            ig = integrated_gradients(model, ckpt, x_img, x_tab, test.masks.copy(), device)
            ig_all = np.concatenate([ig["ig_image"], ig["ig_tabular"]], axis=1)
            shap_all = exact_feature_shapley(model, ckpt, x_img, x_tab, test.masks.copy(), device)
            perm = permutation_importance(
                model, ckpt, x_img, x_tab, test.masks.copy(), test.targets.astype(float),
                feature_names, device,
            )
            fid_ig = fidelity_curves(
                model, ckpt, x_img, x_tab, test.masks.copy(), test.targets.astype(float),
                ig_all, device,
            )
            fid_shap = fidelity_curves(
                model, ckpt, x_img, x_tab, test.masks.copy(), test.targets.astype(float),
                shap_all, device,
            )
            sanity = sanity_check_randomization(
                model, ckpt, x_img, x_tab, test.masks.copy(), ig_all, device
            )
            gallery = _build_gallery(test, mod_shap, ig_all, shap_all, feature_names)
            ref_artifacts = {
                "seed": seed,
                "modality_shapley": mod_shap,
                "emap": emap,
                "ig_completeness_error": ig["mean_abs_completeness_error"],
                "ig_mean_abs": {name: float(np.mean(np.abs(ig_all[:, j]))) for j, name in enumerate(feature_names)},
                "exact_shap_mean_abs": {name: float(np.mean(np.abs(shap_all[:, j]))) for j, name in enumerate(feature_names)},
                "permutation_importance": perm,
                "fidelity_ig": fid_ig,
                "fidelity_exact_shap": fid_shap,
                "sanity_check": sanity,
                "gallery": gallery,
            }

    fig_dir = reports / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_mod = fig_dir / "xai_modalities_emap.png"
    fig_feat = fig_dir / "xai_feature_importance.png"
    fig_fid = fig_dir / "xai_fidelity_sanity.png"
    _plot_modalities_emap(ref_artifacts, per_seed_summary, fig_mod)
    _plot_feature_importance(ref_artifacts, feature_names, len(image_features), fig_feat)
    _plot_fidelity_sanity(ref_artifacts, fig_fid)

    payload = {
        "synthetic_test_only": bool(smoke_test_only),
        "scientific_evaluation": not smoke_test_only,
        "model": "selected_fusion",
        "n_test": len(test),
        "seeds": seeds,
        "feature_names": {"image": image_features, "tabular": tabular_features},
        "multi_seed_stability": per_seed_summary,
        "reference_seed": ref_artifacts["seed"],
        "modality_shapley": {
            k: v for k, v in ref_artifacts["modality_shapley"].items()
            if k not in ("phi_image", "phi_tabular", "v_10", "v_01", "v_11")
        },
        "emap_interactions": ref_artifacts["emap"],
        "intra_modality": {
            "ig_completeness_error": ref_artifacts["ig_completeness_error"],
            "integrated_gradients_mean_abs": ref_artifacts["ig_mean_abs"],
            "exact_shap_mean_abs": ref_artifacts["exact_shap_mean_abs"],
            "permutation_importance": ref_artifacts["permutation_importance"],
        },
        "explanation_evaluation": {
            "fidelity_ig": ref_artifacts["fidelity_ig"],
            "fidelity_exact_shap": ref_artifacts["fidelity_exact_shap"],
            "sanity_check": ref_artifacts["sanity_check"],
        },
        "gallery": ref_artifacts["gallery"],
        "figures": {
            "modalities_emap": str(fig_mod),
            "feature_importance": str(fig_feat),
            "fidelity_sanity": str(fig_fid),
        },
    }
    (reports / "xai_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (reports / "xai_report.md").write_text(_to_markdown(payload), encoding="utf-8")

    import mlflow

    mlflow.set_tracking_uri(get(cfg, "training.tracking_uri"))
    mlflow.set_experiment(get(cfg, "training.tracking_experiment"))
    with mlflow.start_run(run_name="smoke-explainability" if smoke_test_only else "task5-explainability"):
        mlflow.set_tags({
            "stage": "explainability",
            "synthetic_test_only": str(bool(smoke_test_only)).lower(),
            "scientific_evaluation": str(not smoke_test_only).lower(),
        })
        mlflow.log_metrics({
            "shapley_share_image_pct": payload["modality_shapley"]["share_image_pct"],
            "shapley_share_tabular_pct": payload["modality_shapley"]["share_tabular_pct"],
            "emap_additive_variance_share": payload["emap_interactions"]["additive_variance_share"],
            "emap_interaction_variance_share": payload["emap_interactions"]["interaction_variance_share"],
            "fidelity_ig_deletion_gap": payload["explanation_evaluation"]["fidelity_ig"]["deletion_mean_gap_vs_random"],
            "sanity_full_model_spearman": payload["explanation_evaluation"]["sanity_check"]["full_model"]["mean_spearman_rank_corr"],
        })
        mlflow.log_artifact(str(reports / "xai_summary.json"), artifact_path="explainability")
        mlflow.log_artifact(str(reports / "xai_report.md"), artifact_path="explainability")
        for fig_p in payload["figures"].values():
            mlflow.log_artifact(fig_p, artifact_path="explainability")
    return payload


def _plot_modalities_emap(ref: dict, per_seed: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sub = ref["modality_shapley"]["by_subgroup"]
    labels = list(sub.keys())
    img_shares = [sub[k]["share_image_pct"] for k in labels]
    tab_shares = [sub[k]["share_tabular_pct"] for k in labels]
    x = np.arange(len(labels))
    axes[0].barh(x, tab_shares, label="Tabulaire (Météo/Sol)", color="#d39222")
    axes[0].barh(x, img_shares, left=tab_shares, label="Image (NDVI)", color="#176b67")
    axes[0].set_yticks(x)
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].set_xlabel("Part de contribution Shapley (%)")
    axes[0].set_title("Contribution des modalités par sous-groupe")
    axes[0].legend(fontsize=8)

    seeds = list(per_seed.keys())
    add_v = [100.0 * per_seed[s]["emap_additive_variance_share"] for s in seeds]
    int_v = [100.0 * per_seed[s]["emap_interaction_variance_share"] for s in seeds]
    xs = np.arange(len(seeds))
    axes[1].bar(xs, add_v, label="Additif (EMAP)", color="#2d6a9f")
    axes[1].bar(xs, int_v, bottom=add_v, label="Interaction croisée", color="#b84a39")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([f"seed {s}" for s in seeds])
    axes[1].set_ylabel("Part de variance (%)")
    axes[1].set_title("Décomposition EMAP (additif vs interaction)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_feature_importance(ref: dict, feature_names: list[str], n_img: int, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ig_vals = [ref["ig_mean_abs"][f] for f in feature_names]
    sh_vals = [ref["exact_shap_mean_abs"][f] for f in feature_names]
    perm_vals = [ref["permutation_importance"][f]["delta_mae_mean"] for f in feature_names]

    order = np.argsort(sh_vals)
    names_sorted = [feature_names[i] for i in order]
    colors = ["#176b67" if i < n_img else "#d39222" for i in order]

    axes[0].barh(names_sorted, [sh_vals[i] for i in order], color=colors, alpha=0.85, label="ExactSHAP |φ|")
    axes[0].set_title("Importance intra-modalité (ExactSHAP, hg/ha)")
    axes[0].set_xlabel("Contribution moyenne |φ| (hg/ha)")

    y = np.arange(len(names_sorted))
    axes[1].barh(y - 0.18, [ig_vals[i] for i in order], height=0.35, color="#2d6a9f", label="|Integrated Gradients|")
    axes[1].barh(y + 0.18, [max(0.0, perm_vals[i]) for i in order], height=0.35, color="#b84a39", label="Permutation ΔMAE")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(names_sorted)
    axes[1].set_title("Integrated Gradients vs Permutation")
    axes[1].set_xlabel("Importance (hg/ha)")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_fidelity_sanity(ref: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fid_ig = ref["fidelity_ig"]
    fid_sh = ref["fidelity_exact_shap"]
    steps = fid_ig["steps_k"]

    axes[0].plot(steps, fid_ig["deletion_mae_attribution"], marker="o", label="Suppression par |IG|", color="#2d6a9f")
    axes[0].plot(steps, fid_sh["deletion_mae_attribution"], marker="s", label="Suppression par |ExactSHAP|", color="#176b67")
    axes[0].plot(steps, fid_ig["deletion_mae_random"], "--", label="Suppression aléatoire", color="#71869a")
    axes[0].set_title("Fidélité (courbe de suppression)")
    axes[0].set_xlabel("Nombre de variables masquées (k)")
    axes[0].set_ylabel("MAE test (hg/ha)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].plot(steps, fid_ig["insertion_mae_attribution"], marker="o", label="Insertion par |IG|", color="#2d6a9f")
    axes[1].plot(steps, fid_sh["insertion_mae_attribution"], marker="s", label="Insertion par |ExactSHAP|", color="#176b67")
    axes[1].plot(steps, fid_ig["insertion_mae_random"], "--", label="Insertion aléatoire", color="#71869a")
    axes[1].set_title("Fidélité (courbe d'insertion)")
    axes[1].set_xlabel("Nombre de variables insérées (k)")
    axes[1].set_ylabel("MAE test (hg/ha)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _to_markdown(p: dict) -> str:
    ms = p["modality_shapley"]
    em = p["emap_interactions"]
    ev = p["explanation_evaluation"]
    lines = [
        "# Explicabilité multimodale — XAI (Tâche 5, Partie E)",
        "",
        f"Modèle étudié : **`{p['model']}`** sur **{p['n_test']}** observations de test "
        f"(graine de référence **{p['reference_seed']}**, stabilité vérifiée sur {p['seeds']}).",
        "",
        "## E.1 Contribution des modalités (Shapley exact & projection EMAP)",
        "",
        f"- **Shapley modalités** : Image = **{ms['mean_abs_phi_image']:.1f} hg/ha ({ms['share_image_pct']:.1f} %)**, "
        f"Tabulaire = **{ms['mean_abs_phi_tabular']:.1f} hg/ha ({ms['share_tabular_pct']:.1f} %)**.",
        f"- **Projection EMAP (Hessel & Lee, 2020)** sur {em['n_pairs']} paires : "
        f"part de variance additive = **{100*em['additive_variance_share']:.1f} %**, "
        f"part d'interaction croisée = **{100*em['interaction_variance_share']:.1f} %** "
        f"(MAE originale = {em['mae_original']:.1f} vs EMAP additive = {em['mae_emap_additive']:.1f}).",
        "",
        "| Sous-groupe | n | Part Image | Part Tabulaire | MAE |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, item in ms["by_subgroup"].items():
        lines.append(
            f"| {label} | {item['n']} | {item['share_image_pct']:.1f}% | {item['share_tabular_pct']:.1f}% | {item['mae']:.1f} |"
        )

    lines += [
        "",
        "## E.2 Explications intra-modalités",
        "",
        f"Erreur moyenne de complétude Integrated Gradients : **{p['intra_modality']['ig_completeness_error']:.4f} hg/ha**.",
        "",
        "| Variable | Modalité | |ExactSHAP| (hg/ha) | |Integrated Gradients| (hg/ha) | Permutation ΔMAE (hg/ha) |",
        "|---|---|---:|---:|---:|",
    ]
    img_set = set(p["feature_names"]["image"])
    all_feats = p["feature_names"]["image"] + p["feature_names"]["tabular"]
    all_feats_sorted = sorted(all_feats, key=lambda f: p["intra_modality"]["exact_shap_mean_abs"][f], reverse=True)
    for feat in all_feats_sorted:
        mod = "Image" if feat in img_set else "Tabulaire"
        sh = p["intra_modality"]["exact_shap_mean_abs"][feat]
        igv = p["intra_modality"]["integrated_gradients_mean_abs"][feat]
        pm = p["intra_modality"]["permutation_importance"][feat]["delta_mae_mean"]
        lines.append(f"| `{feat}` | {mod} | {sh:.1f} | {igv:.1f} | {pm:+.1f} |")

    fid_ig = ev["fidelity_ig"]
    fid_sh = ev["fidelity_exact_shap"]
    sc = ev["sanity_check"]
    lines += [
        "",
        "## E.3 Évaluation des explications (Fidélité & Cohérence)",
        "",
        f"- **Fidélité Integrated Gradients** : écart moyen suppression vs aléatoire = **{fid_ig['deletion_mean_gap_vs_random']:+.1f} hg/ha**, "
        f"insertion = **{fid_ig['insertion_mean_gap_vs_random']:+.1f} hg/ha** (fidèle = `{fid_ig['faithful']}`).",
        f"- **Fidélité ExactSHAP** : écart moyen suppression vs aléatoire = **{fid_sh['deletion_mean_gap_vs_random']:+.1f} hg/ha**, "
        f"insertion = **{fid_sh['insertion_mean_gap_vs_random']:+.1f} hg/ha** (fidèle = `{fid_sh['faithful']}`).",
        "- **Sanity check (randomisation des poids)** :",
        f"  - Tête seule (`head_only`) : Spearman ρ = **{sc['head_only']['mean_spearman_rank_corr']:+.3f}**, "
        f"cosinus = **{sc['head_only']['mean_cosine_similarity']:+.3f}**.",
        f"  - Modèle complet (`full_model`) : Spearman ρ = **{sc['full_model']['mean_spearman_rank_corr']:+.3f}**, "
        f"cosinus = **{sc['full_model']['mean_cosine_similarity']:+.3f}**.",
        "",
        "## Galerie commentée (meilleurs et pires exemples)",
        "",
    ]
    for group_title, key in (("Meilleures prédictions (faible erreur)", "best_predictions"),
                             ("Pires erreurs", "worst_predictions")):
        lines.append(f"### {group_title}")
        lines.append("")
        for item in p["gallery"][key]:
            top_sh = ", ".join(f"`{x['feature']}`={x['value']:+.0f}" for x in item["top_exact_shap"])
            top_ig = ", ".join(f"`{x['feature']}`={x['value']:+.0f}" for x in item["top_integrated_gradients"])
            lines.append(
                f"- **{item['sample_id']}** — réel={item['target']:.0f}, prédit={item['prediction']:.0f} "
                f"(erreur={item['abs_error']:.0f}) | Shapley modalités : φ_img={item['phi_image']:+.0f}, "
                f"φ_tab={item['phi_tabular']:+.0f} | Top ExactSHAP : {top_sh} | Top IG : {top_ig}"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--smoke-test-only", action="store_true")
    args = ap.parse_args(argv)
    payload = run_explainability(load_config(args.config), smoke_test_only=args.smoke_test_only)
    print(json.dumps({
        "share_image_pct": payload["modality_shapley"]["share_image_pct"],
        "share_tabular_pct": payload["modality_shapley"]["share_tabular_pct"],
        "emap_additive_share": payload["emap_interactions"]["additive_variance_share"],
        "fidelity_ig_gap": payload["explanation_evaluation"]["fidelity_ig"]["deletion_mean_gap_vs_random"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
