"""Évaluation de la robustesse multimodale à l'inférence (Tâche 5, Partie D).

Tests exécutés sur le jeu de test verrouillé sans ré-entraînement :
1. Modalités manquantes (taux d'absence 0 %, 25 %, 50 %, 100 %) pour image et tabulaire.
2. Bruit et corruptions réalistes par modalité :
   - bruit gaussien additif d'intensité croissante (σ = 0 .. 2.0 en unités standardisées) ;
   - occlusion / dégradation NDVI croissante pour l'image ;
   - valeurs aberrantes (outliers ±4σ) pour le tabulaire.
3. Incohérence inter-modalités : permutation des paires (image_i, tabulaire_j) pour i != j,
   en mesurant à la fois la dégradation MAE et la modalité suivie par le modèle.
4. Décalage de distribution (période 2023 vs 2024, macro-région Méditerranée vs Europe,
   et régime climatique chaud/sec vs tempéré).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import get, load_config, path_of
from src.errors import QualityGateError
from src.fusion.metrics import mae, r2, rmse
from src.training.data import MultimodalCSVDataset
from src.training.engine import VARIANTS, _guard, _seed
from src.training.models import build_model

MISSING_RATES = (0.0, 0.25, 0.50, 1.0)
NOISE_SIGMAS = (0.0, 0.10, 0.25, 0.50, 1.0, 2.0)
CORRUPTION_RATES = (0.0, 0.10, 0.25, 0.50, 0.75)
MISMATCH_RATES = (0.0, 0.25, 0.50, 1.0)
REPEATS_RANDOM = 10
MEDITERRANEAN_NORTH_AFRICA = {
    "Algeria", "Egypt", "Greece", "Italy", "Morocco", "Spain", "Tunisia", "Turkey",
}


def _load_checkpoints(reports: Path, seeds: list[int], device: str) -> dict[str, list[dict]]:
    loaded: dict[str, list[dict]] = {}
    for variant in VARIANTS:
        entries = []
        for seed in seeds:
            ckpt_path = reports / "models" / f"seed_{seed}" / f"{variant}.pt"
            if not ckpt_path.is_file():
                raise QualityGateError(f"Checkpoint absent pour robustesse : {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = build_model(
                variant, ckpt["n_image"], ckpt["n_tabular"],
                ckpt["hidden"], ckpt["latent"], ckpt["dropout"],
            )
            model.load_state_dict(ckpt["state_dict"])
            model.to(device).eval()
            entries.append({"seed": seed, "ckpt": ckpt, "model": model})
        loaded[variant] = entries
    return loaded


def _predict_ckpt(entry: dict, x_img_raw: np.ndarray, x_tab_raw: np.ndarray,
                  mask: np.ndarray, device: str,
                  scaled_img_override: np.ndarray | None = None,
                  scaled_tab_override: np.ndarray | None = None) -> np.ndarray:
    ckpt = entry["ckpt"]
    x_img = (
        scaled_img_override
        if scaled_img_override is not None
        else ((x_img_raw - ckpt["image_mean"]) / ckpt["image_scale"]).astype(np.float32)
    )
    x_tab = (
        scaled_tab_override
        if scaled_tab_override is not None
        else ((x_tab_raw - ckpt["tabular_mean"]) / ckpt["tabular_scale"]).astype(np.float32)
    )
    with torch.no_grad():
        pred = entry["model"](
            torch.from_numpy(x_img).to(device),
            torch.from_numpy(x_tab).to(device),
            torch.from_numpy(mask.astype(np.float32)).to(device),
        ).cpu().numpy()
    return (pred * ckpt["target_scale"] + ckpt["target_mean"]).astype(float)


def _eval_preds(target: np.ndarray, preds: list[np.ndarray]) -> dict[str, float | None]:
    maes = [mae(target, p) for p in preds]
    rmses = [rmse(target, p) for p in preds]
    r2s = [v for v in (r2(target, p) for p in preds) if v is not None]
    return {
        "mae_mean": float(np.mean(maes)),
        "mae_std": float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.0,
        "rmse_mean": float(np.mean(rmses)),
        "r2_mean": float(np.mean(r2s)) if r2s else None,
    }


def _drop_indices(n: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    k = int(round(rate * n))
    if k <= 0:
        return np.zeros(n, dtype=bool)
    if k >= n:
        return np.ones(n, dtype=bool)
    chosen = rng.choice(n, size=k, replace=False)
    dropped = np.zeros(n, dtype=bool)
    dropped[chosen] = True
    return dropped


def _missingness_experiments(loaded: dict, test: MultimodalCSVDataset, device: str) -> dict:
    n = len(test)
    target = test.targets.astype(float)
    out: dict[str, dict] = {"image": {}, "tabular": {}}
    for modality, col_idx in (("image", 0), ("tabular", 1)):
        for rate in MISSING_RATES:
            repeats = 1 if rate in (0.0, 1.0) else REPEATS_RANDOM
            by_variant: dict[str, dict] = {}
            for variant, entries in loaded.items():
                seed_maes = []
                seed_rmses = []
                for entry in entries:
                    rng = np.random.default_rng(1000 + entry["seed"] + int(rate * 100) + col_idx)
                    rep_preds = []
                    for _ in range(repeats):
                        mask = test.masks.copy()
                        dropped = _drop_indices(n, rate, rng)
                        mask[dropped, col_idx] = 0.0
                        rep_preds.append(_predict_ckpt(entry, test.image, test.tabular, mask, device))
                    mean_pred = np.mean(rep_preds, axis=0)
                    seed_maes.append(float(np.mean([mae(target, p) for p in rep_preds])))
                    seed_rmses.append(float(np.mean([rmse(target, p) for p in rep_preds])))
                    _ = mean_pred
                by_variant[variant] = {
                    "mae_mean": float(np.mean(seed_maes)),
                    "mae_std": float(np.std(seed_maes, ddof=1)) if len(seed_maes) > 1 else 0.0,
                    "rmse_mean": float(np.mean(seed_rmses)),
                }
            out[modality][f"{int(round(rate * 100))}%"] = by_variant
    return out


def _noise_and_corruption_experiments(loaded: dict, test: MultimodalCSVDataset,
                                      image_features: list[str], device: str) -> dict:
    n = len(test)
    target = test.targets.astype(float)
    gaussian: dict[str, dict] = {"image": {}, "tabular": {}}
    for modality in ("image", "tabular"):
        for sigma in NOISE_SIGMAS:
            by_variant = {}
            for variant, entries in loaded.items():
                seed_maes = []
                for entry in entries:
                    ckpt = entry["ckpt"]
                    x_img_s = ((test.image - ckpt["image_mean"]) / ckpt["image_scale"]).astype(np.float32)
                    x_tab_s = ((test.tabular - ckpt["tabular_mean"]) / ckpt["tabular_scale"]).astype(np.float32)
                    rng = np.random.default_rng(2000 + entry["seed"] + int(sigma * 100))
                    repeats = 1 if sigma == 0.0 else REPEATS_RANDOM
                    rep_maes = []
                    for _ in range(repeats):
                        img_in = x_img_s.copy()
                        tab_in = x_tab_s.copy()
                        if sigma > 0:
                            if modality == "image":
                                img_in = img_in + rng.normal(0.0, sigma, size=img_in.shape).astype(np.float32)
                            else:
                                tab_in = tab_in + rng.normal(0.0, sigma, size=tab_in.shape).astype(np.float32)
                        pred = _predict_ckpt(
                            entry, test.image, test.tabular, test.masks.copy(), device,
                            scaled_img_override=img_in, scaled_tab_override=tab_in,
                        )
                        rep_maes.append(mae(target, pred))
                    seed_maes.append(float(np.mean(rep_maes)))
                by_variant[variant] = {
                    "mae_mean": float(np.mean(seed_maes)),
                    "mae_std": float(np.std(seed_maes, ddof=1)) if len(seed_maes) > 1 else 0.0,
                }
            gaussian[modality][str(sigma)] = by_variant

    # Realistic modality corruptions:
    # 1) Image cloud/occlusion simulation: masked_ratio pushed toward 1, NDVI attenuated + noisy.
    image_occlusion: dict[str, dict] = {}
    masked_idx = image_features.index("masked_ratio") if "masked_ratio" in image_features else None
    for rate in CORRUPTION_RATES:
        by_variant = {}
        for variant, entries in loaded.items():
            seed_maes = []
            for entry in entries:
                rng = np.random.default_rng(3000 + entry["seed"] + int(rate * 100))
                repeats = 1 if rate == 0.0 else REPEATS_RANDOM
                rep_maes = []
                for _ in range(repeats):
                    raw_img = test.image.copy()
                    if rate > 0:
                        for j, col in enumerate(image_features):
                            if col == "masked_ratio":
                                raw_img[:, j] = np.clip(raw_img[:, j] + rate * (1.0 - raw_img[:, j]), 0.0, 1.0)
                            elif col == "ndvi_std":
                                raw_img[:, j] = raw_img[:, j] * (1.0 - 0.5 * rate)
                            else:
                                raw_img[:, j] = raw_img[:, j] * (1.0 - 0.6 * rate) + rng.normal(
                                    0.0, 0.1 * rate, size=n
                                ).astype(np.float32)
                        if masked_idx is not None:
                            raw_img[:, masked_idx] = np.clip(raw_img[:, masked_idx], 0.0, 1.0)
                    pred = _predict_ckpt(entry, raw_img, test.tabular, test.masks.copy(), device)
                    rep_maes.append(mae(target, pred))
                seed_maes.append(float(np.mean(rep_maes)))
            by_variant[variant] = {
                "mae_mean": float(np.mean(seed_maes)),
                "mae_std": float(np.std(seed_maes, ddof=1)) if len(seed_maes) > 1 else 0.0,
            }
        image_occlusion[f"{int(round(rate * 100))}%"] = by_variant

    # 2) Tabular outliers: ±4σ spikes injected on a growing fraction of rows.
    tabular_outliers: dict[str, dict] = {}
    for rate in CORRUPTION_RATES:
        by_variant = {}
        for variant, entries in loaded.items():
            seed_maes = []
            for entry in entries:
                ckpt = entry["ckpt"]
                x_img_s = ((test.image - ckpt["image_mean"]) / ckpt["image_scale"]).astype(np.float32)
                x_tab_s = ((test.tabular - ckpt["tabular_mean"]) / ckpt["tabular_scale"]).astype(np.float32)
                rng = np.random.default_rng(4000 + entry["seed"] + int(rate * 100))
                repeats = 1 if rate == 0.0 else REPEATS_RANDOM
                rep_maes = []
                for _ in range(repeats):
                    tab_in = x_tab_s.copy()
                    if rate > 0:
                        rows_hit = _drop_indices(n, rate, rng)
                        cols_hit = rng.integers(0, tab_in.shape[1], size=int(rows_hit.sum()))
                        signs = rng.choice([-1.0, 1.0], size=int(rows_hit.sum())).astype(np.float32)
                        tab_in[rows_hit, cols_hit] += 4.0 * signs
                    pred = _predict_ckpt(
                        entry, test.image, test.tabular, test.masks.copy(), device,
                        scaled_img_override=x_img_s, scaled_tab_override=tab_in,
                    )
                    rep_maes.append(mae(target, pred))
                seed_maes.append(float(np.mean(rep_maes)))
            by_variant[variant] = {
                "mae_mean": float(np.mean(seed_maes)),
                "mae_std": float(np.std(seed_maes, ddof=1)) if len(seed_maes) > 1 else 0.0,
            }
        tabular_outliers[f"{int(round(rate * 100))}%"] = by_variant

    return {
        "gaussian_sigma": gaussian,
        "image_cloud_occlusion": image_occlusion,
        "tabular_outliers_4sigma": tabular_outliers,
    }


def _derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Permutation without fixed points (when n >= 2)."""
    if n < 2:
        return np.arange(n)
    perm = rng.permutation(n)
    for i in range(n):
        if perm[i] == i:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
    return perm


def _mismatch_experiments(loaded: dict, test: MultimodalCSVDataset, device: str) -> dict:
    n = len(test)
    target = test.targets.astype(float)
    out: dict[str, dict] = {}
    for rate in MISMATCH_RATES:
        by_variant = {}
        for variant in ("simple_fusion", "selected_fusion"):
            entries = loaded[variant]
            maes_vs_img_target = []
            maes_vs_tab_target = []
            dist_to_img_coherent = []
            dist_to_tab_coherent = []
            follows_tabular_pct = []
            for entry in entries:
                rng = np.random.default_rng(5000 + entry["seed"] + int(rate * 100))
                perm = _derangement(n, rng)
                selected_mask = _drop_indices(n, rate, rng)
                paired_tab = test.tabular.copy()
                paired_tab[selected_mask] = test.tabular[perm[selected_mask]]
                target_tab = target.copy()
                target_tab[selected_mask] = target[perm[selected_mask]]

                pred_coherent = _predict_ckpt(entry, test.image, test.tabular, test.masks.copy(), device)
                pred_mixed = _predict_ckpt(entry, test.image, paired_tab, test.masks.copy(), device)
                maes_vs_img_target.append(mae(target, pred_mixed))
                maes_vs_tab_target.append(mae(target_tab, pred_mixed))

                if selected_mask.any():
                    d_img = np.abs(pred_mixed[selected_mask] - pred_coherent[selected_mask])
                    d_tab = np.abs(pred_mixed[selected_mask] - pred_coherent[perm[selected_mask]])
                    dist_to_img_coherent.append(float(np.mean(d_img)))
                    dist_to_tab_coherent.append(float(np.mean(d_tab)))
                    follows_tabular_pct.append(float(100.0 * np.mean(d_tab < d_img)))
                else:
                    dist_to_img_coherent.append(0.0)
                    dist_to_tab_coherent.append(0.0)
                    follows_tabular_pct.append(0.0)

            by_variant[variant] = {
                "mae_vs_image_sample_target": float(np.mean(maes_vs_img_target)),
                "mae_vs_tabular_sample_target": float(np.mean(maes_vs_tab_target)),
                "mean_shift_from_image_coherent": float(np.mean(dist_to_img_coherent)),
                "mean_shift_from_tabular_coherent": float(np.mean(dist_to_tab_coherent)),
                "follows_tabular_pct": float(np.mean(follows_tabular_pct)),
            }
        out[f"{int(round(rate * 100))}%"] = by_variant
    return out


def _distribution_shift_experiments(loaded: dict, train: MultimodalCSVDataset,
                                    test: MultimodalCSVDataset,
                                    tabular_features: list[str], device: str) -> dict:
    years = [str(k.get("Year", "")) for k in test.keys]
    areas = [str(k.get("Area", "")) for k in test.keys]
    temp_idx = tabular_features.index("avg_temp") if "avg_temp" in tabular_features else None
    temp_median = float(np.median(train.tabular[:, temp_idx])) if temp_idx is not None else 0.0

    groups: dict[str, dict[str, np.ndarray]] = {
        "temporal_period": {
            "2023": np.asarray([y == "2023" for y in years]),
            "2024": np.asarray([y == "2024" for y in years]),
        },
        "geographic_region": {
            "Méditerranée / Afrique du Nord": np.asarray([a in MEDITERRANEAN_NORTH_AFRICA for a in areas]),
            "Europe tempérée / continentale": np.asarray([a not in MEDITERRANEAN_NORTH_AFRICA for a in areas]),
        },
    }
    if temp_idx is not None:
        groups["thermal_regime_vs_train_median"] = {
            f"Chaud (avg_temp > {temp_median:.1f}°C)": test.tabular[:, temp_idx] > temp_median,
            f"Tempéré (avg_temp ≤ {temp_median:.1f}°C)": test.tabular[:, temp_idx] <= temp_median,
        }

    out: dict[str, dict] = {}
    target = test.targets.astype(float)
    for shift_name, subgroups in groups.items():
        out[shift_name] = {}
        for label, idx_mask in subgroups.items():
            if not idx_mask.any():
                continue
            sub_res = {"n": int(idx_mask.sum()), "variants": {}}
            for variant, entries in loaded.items():
                preds = [
                    _predict_ckpt(entry, test.image, test.tabular, test.masks.copy(), device)[idx_mask]
                    for entry in entries
                ]
                sub_res["variants"][variant] = _eval_preds(target[idx_mask], preds)
            out[shift_name][label] = sub_res
    return out


def run_robustness(cfg: dict, smoke_test_only: bool = False) -> dict:
    _guard(cfg, smoke_test_only)
    reports = path_of(cfg, "paths.reports")
    processed = path_of(cfg, "paths.processed")
    seeds = [int(s) for s in get(cfg, "training.seeds")]
    image_features = list(get(cfg, "fusion.image_features"))
    tabular_features = list(get(cfg, "fusion.tabular_features"))
    device = get(cfg, "training.device")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    _seed(seeds[0])
    train_data = MultimodalCSVDataset(processed / "train.csv", image_features, tabular_features, get(cfg, "fusion.target"))
    test_data = MultimodalCSVDataset(processed / "test.csv", image_features, tabular_features, get(cfg, "fusion.target"))
    loaded = _load_checkpoints(reports, seeds, device)

    missing = _missingness_experiments(loaded, test_data, device)
    noise = _noise_and_corruption_experiments(loaded, test_data, image_features, device)
    mismatch = _mismatch_experiments(loaded, test_data, device)
    shift = _distribution_shift_experiments(loaded, train_data, test_data, tabular_features, device)

    fig_dir = reports / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "robustness_curves.png"
    _plot_robustness(missing, noise, mismatch, fig_path)

    payload = {
        "synthetic_test_only": bool(smoke_test_only),
        "scientific_evaluation": not smoke_test_only,
        "n_test": len(test_data),
        "seeds": seeds,
        "missing_modalities": missing,
        "noise_and_corruptions": noise,
        "modality_mismatch": mismatch,
        "distribution_shift": shift,
        "figure": str(fig_path),
    }
    (reports / "robustness_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (reports / "robustness_report.md").write_text(_to_markdown(payload), encoding="utf-8")

    import mlflow

    mlflow.set_tracking_uri(get(cfg, "training.tracking_uri"))
    mlflow.set_experiment(get(cfg, "training.tracking_experiment"))
    with mlflow.start_run(run_name="smoke-robustness" if smoke_test_only else "task5-robustness"):
        mlflow.set_tags({
            "stage": "robustness",
            "synthetic_test_only": str(bool(smoke_test_only)).lower(),
            "scientific_evaluation": str(not smoke_test_only).lower(),
        })
        for variant in ("simple_fusion", "selected_fusion"):
            mlflow.log_metric(f"{variant}.missing_image_100_mae", missing["image"]["100%"][variant]["mae_mean"])
            mlflow.log_metric(f"{variant}.missing_tabular_100_mae", missing["tabular"]["100%"][variant]["mae_mean"])
            mlflow.log_metric(f"{variant}.noise_tab_1.0_mae", noise["gaussian_sigma"]["tabular"]["1.0"][variant]["mae_mean"])
            mlflow.log_metric(f"{variant}.mismatch_100_follows_tabular_pct", mismatch["100%"][variant]["follows_tabular_pct"])
        mlflow.log_artifact(str(reports / "robustness_summary.json"), artifact_path="robustness")
        mlflow.log_artifact(str(reports / "robustness_report.md"), artifact_path="robustness")
        mlflow.log_artifact(str(fig_path), artifact_path="robustness")

    return payload


def _plot_robustness(missing: dict, noise: dict, mismatch: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    colors = {
        "image_only": "#71869a",
        "tabular_only": "#d39222",
        "simple_fusion": "#2d6a9f",
        "selected_fusion": "#176b67",
    }

    rates = [int(r * 100) for r in MISSING_RATES]
    for idx, (mod, title) in enumerate((("image", "Absence d'image à l'inférence"), ("tabular", "Absence de tabulaire à l'inférence"))):
        ax = axes[0, idx]
        for variant in VARIANTS:
            ys = [missing[mod][f"{r}%"][variant]["mae_mean"] for r in rates]
            ax.plot(rates, ys, marker="o", label=variant, color=colors[variant], linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Taux d'absence (%)")
        ax.set_ylabel("MAE test (hg/ha)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    sigmas = list(NOISE_SIGMAS)
    for variant in VARIANTS:
        axes[1, 0].plot(
            sigmas,
            [noise["gaussian_sigma"]["tabular"][str(s)][variant]["mae_mean"] for s in sigmas],
            marker="o", label=f"{variant} (tabulaire)", color=colors[variant], linewidth=2,
        )
        axes[1, 0].plot(
            sigmas,
            [noise["gaussian_sigma"]["image"][str(s)][variant]["mae_mean"] for s in sigmas],
            marker="s", linestyle="--", alpha=0.75, label=f"{variant} (image)", color=colors[variant], linewidth=1.4,
        )
    axes[1, 0].set_title("Bruit gaussien par modalité (intensité σ)")
    axes[1, 0].set_xlabel("Intensité du bruit σ (écarts-types)")
    axes[1, 0].set_ylabel("MAE test (hg/ha)")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend(fontsize=7, ncol=2)

    m_rates = [int(r * 100) for r in MISMATCH_RATES]
    for variant in ("simple_fusion", "selected_fusion"):
        axes[1, 1].plot(
            m_rates,
            [mismatch[f"{r}%"][variant]["mae_vs_image_sample_target"] for r in m_rates],
            marker="o", label=f"{variant} (vs cible image)", color=colors[variant], linewidth=2,
        )
        axes[1, 1].plot(
            m_rates,
            [mismatch[f"{r}%"][variant]["mae_vs_tabular_sample_target"] for r in m_rates],
            marker="^", linestyle="--", label=f"{variant} (vs cible tabulaire)", color=colors[variant], linewidth=1.5,
        )
    axes[1, 1].set_title("Incohérence inter-modalités (paires permutées)")
    axes[1, 1].set_xlabel("Part de paires incohérentes (%)")
    axes[1, 1].set_ylabel("MAE (hg/ha)")
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _to_markdown(p: dict) -> str:
    lines = [
        "# Évaluation de robustesse multimodale (Tâche 5, Partie D)",
        "",
        f"Jeu de test : **{p['n_test']}** observations, graines **{p['seeds']}**.",
        "",
        "## 1. Modalités manquantes à l'inférence (MAE moyenne)",
        "",
        "| Modalité absente | Taux | `image_only` | `tabular_only` | `simple_fusion` | `selected_fusion` |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for mod in ("image", "tabular"):
        for rate in ("0%", "25%", "50%", "100%"):
            row = p["missing_modalities"][mod][rate]
            lines.append(
                f"| {mod} | {rate} | {row['image_only']['mae_mean']:.1f} | {row['tabular_only']['mae_mean']:.1f} | "
                f"{row['simple_fusion']['mae_mean']:.1f} | {row['selected_fusion']['mae_mean']:.1f} |"
            )

    lines += [
        "",
        "## 2. Bruit gaussien additif (MAE moyenne en fonction de σ)",
        "",
        "| Modalité bruitée | σ | `image_only` | `tabular_only` | `simple_fusion` | `selected_fusion` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mod in ("image", "tabular"):
        for s in NOISE_SIGMAS:
            row = p["noise_and_corruptions"]["gaussian_sigma"][mod][str(s)]
            lines.append(
                f"| {mod} | {s} | {row['image_only']['mae_mean']:.1f} | {row['tabular_only']['mae_mean']:.1f} | "
                f"{row['simple_fusion']['mae_mean']:.1f} | {row['selected_fusion']['mae_mean']:.1f} |"
            )

    lines += [
        "",
        "## 3. Corruptions réalistes (occlusion nuageuse image & outliers ±4σ tabulaire)",
        "",
        "| Taux | Occlusion image (`selected_fusion`) | Occlusion image (`image_only`) | Outliers ±4σ tabulaire (`selected_fusion`) | Outliers ±4σ tabulaire (`tabular_only`) |",
        "|---|---:|---:|---:|---:|",
    ]
    for rate in ("0%", "10%", "25%", "50%", "75%"):
        occ = p["noise_and_corruptions"]["image_cloud_occlusion"][rate]
        outl = p["noise_and_corruptions"]["tabular_outliers_4sigma"][rate]
        lines.append(
            f"| {rate} | {occ['selected_fusion']['mae_mean']:.1f} | {occ['image_only']['mae_mean']:.1f} | "
            f"{outl['selected_fusion']['mae_mean']:.1f} | {outl['tabular_only']['mae_mean']:.1f} |"
        )

    lines += [
        "",
        "## 4. Incohérence inter-modalités (permutation image_i + tabulaire_j)",
        "",
        "| Taux incohérent | Modèle | MAE vs cible image | MAE vs cible tabulaire | Suit le tabulaire (%) |",
        "|---|---|---:|---:|---:|",
    ]
    for rate in ("0%", "25%", "50%", "100%"):
        for variant in ("simple_fusion", "selected_fusion"):
            m = p["modality_mismatch"][rate][variant]
            lines.append(
                f"| {rate} | `{variant}` | {m['mae_vs_image_sample_target']:.1f} | "
                f"{m['mae_vs_tabular_sample_target']:.1f} | {m['follows_tabular_pct']:.1f}% |"
            )

    lines += ["", "## 5. Décalage de distribution (sous-groupes du test)", ""]
    for shift_name, subgroups in p["distribution_shift"].items():
        lines.append(f"### {shift_name}")
        lines.append("")
        lines.append("| Sous-groupe | n | `image_only` | `tabular_only` | `simple_fusion` | `selected_fusion` |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for label, s in subgroups.items():
            v = s["variants"]
            lines.append(
                f"| {label} | {s['n']} | {v['image_only']['mae_mean']:.1f} | {v['tabular_only']['mae_mean']:.1f} | "
                f"{v['simple_fusion']['mae_mean']:.1f} | {v['selected_fusion']['mae_mean']:.1f} |"
            )
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--smoke-test-only", action="store_true")
    args = ap.parse_args(argv)
    payload = run_robustness(load_config(args.config), smoke_test_only=args.smoke_test_only)
    print(json.dumps({
        "n_test": payload["n_test"],
        "selected_fusion_missing_image_100": payload["missing_modalities"]["image"]["100%"]["selected_fusion"]["mae_mean"],
        "selected_fusion_missing_tab_100": payload["missing_modalities"]["tabular"]["100%"]["selected_fusion"]["mae_mean"],
        "selected_fusion_mismatch_100_follows_tabular_pct": payload["modality_mismatch"]["100%"]["selected_fusion"]["follows_tabular_pct"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
