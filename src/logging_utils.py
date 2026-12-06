"""Logs structurés, statistiques par étape et manifestes de traçabilité."""

from __future__ import annotations

import hashlib
import json
import logging
import importlib.metadata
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
    """Return a SHA-256 digest over the complete file contents."""
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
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
        self._fingerprints: dict[str, dict[str, Any]] = {}
        self._fingerprints[str(Path(config_path).resolve())] = fingerprint(Path(config_path))
        packages = {}
        for package in ("numpy", "rasterio", "PyYAML", "pystac-client", "planetary-computer", "requests"):
            try:
                packages[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                packages[package] = None
        self.payload: dict[str, Any] = {
            "run_id": self.run_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "config": {"path": str(Path(config_path).resolve()), **self._fingerprints[str(Path(config_path).resolve())]},
            "runtime": {"python": sys.version.split()[0], "packages": packages},
            "git_commit": git_commit(),
            "status": "running",
            "inputs": [],
            "stages": {},
        }

    def add_input(self, path: Path) -> None:
        path = Path(path)
        resolved = str(path.resolve())
        if any(item.get("path") == resolved for item in self.payload["inputs"]):
            return
        self.payload["inputs"].append({"path": resolved, **self._fingerprint(path)})

    def _fingerprint(self, path: Path) -> dict[str, Any]:
        resolved = str(Path(path).resolve())
        if resolved not in self._fingerprints:
            self._fingerprints[resolved] = fingerprint(Path(path))
        return self._fingerprints[resolved]

    def stage(self, name: str, inputs: list[Path] | None = None, **stats: Any) -> None:
        files = []
        for path in inputs or []:
            path = Path(path)
            if path.is_file():
                files.append({"path": str(path.resolve()), **self._fingerprint(path)})
        self.payload["stages"][name] = {"inputs": files, **stats}

    def write_stage(self, name: str, inputs: list[Path], stats: dict[str, Any]) -> Path:
        """Write deterministic per-stage provenance for DVC-cached executions."""
        files = []
        for path in inputs:
            path = Path(path)
            if not path.is_file():
                continue
            try:
                display_path = path.resolve().relative_to(ROOT).as_posix()
            except ValueError:
                display_path = path.name
            files.append({"path": display_path, **self._fingerprint(path)})
        config_payload = dict(self.payload["config"])
        try:
            config_payload["path"] = Path(config_payload["path"]).resolve().relative_to(ROOT).as_posix()
        except ValueError:
            config_payload["path"] = Path(config_payload["path"]).name
        payload = {
            "stage": name,
            "config": config_payload,
            "git_commit": self.payload["git_commit"],
            "runtime": self.payload["runtime"],
            "inputs": files,
            "result": stats,
        }
        target = self.directory / "stages" / f"{name}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return target

    def finish(self, status: str) -> Path:
        self.payload["status"] = status
        self.payload["finished_at"] = datetime.now(timezone.utc).isoformat()
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f"{self.run_id}.json"
        target.write_text(
            json.dumps(self.payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return target
