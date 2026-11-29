"""Logs structurés, statistiques par étape et manifestes de traçabilité."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import ROOT


def get_logger(name: str = "pipeline") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        if hasattr(sys.stdout, "reconfigure"):
            try:
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, ValueError):
                pass
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def fingerprint(path: Path) -> dict[str, Any]:
    """Empreinte rapide : taille + hash des 1ers et derniers Mo."""
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256()
    digest.update(str(size).encode())
    with path.open("rb") as fh:
        digest.update(fh.read(1024 * 1024))
        if size > 2 * 1024 * 1024:
            fh.seek(-1024 * 1024, 2)
            digest.update(fh.read(1024 * 1024))
    return {"name": path.name, "bytes": size, "sha256": digest.hexdigest()}


def git_commit() -> str | None:
    if not shutil.which("git"):
        return None
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or None
    except (subprocess.SubprocessError, OSError):
        return None


class StatsRecorder:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.payload: dict[str, Any] = {"stages": {}}

    def record(self, stage: str, **stats: Any) -> None:
        self.payload["stages"][stage] = stats

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )


class Manifest:
    def __init__(self, directory: Path, config_path: str):
        self.directory = Path(directory)
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.payload: dict[str, Any] = {
            "run_id": self.run_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "config": fingerprint(Path(config_path)),
            "git_commit": git_commit(),
            "status": "running",
            "inputs": [],
            "stages": {},
        }

    def add_input(self, path: Path) -> None:
        self.payload["inputs"].append(fingerprint(path))

    def stage(self, name: str, **stats: Any) -> None:
        self.payload["stages"][name] = stats

    def finish(self, status: str) -> Path:
        self.payload["status"] = status
        self.payload["finished_at"] = datetime.now(timezone.utc).isoformat()
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f"{self.run_id}.json"
        target.write_text(
            json.dumps(self.payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return target
