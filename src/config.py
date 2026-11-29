"""Chargement de la configuration externalisée (Tâche 3, partie A)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else ROOT / "configs" / "params.yaml"
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    with cfg_path.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration invalide : {cfg_path}")
    cfg["_config_path"] = str(cfg_path)
    return cfg


def get(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def path_of(cfg: dict[str, Any], dotted: str) -> Path:
    value = get(cfg, dotted)
    if value is None:
        raise KeyError(f"Chemin absent de la configuration : {dotted}")
    path = Path(value)
    return path if path.is_absolute() else ROOT / path
