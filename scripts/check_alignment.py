"""Vérification autonome de l'alignement et des seuils scientifiques du split.

Usage :
    python scripts/check_alignment.py --config configs/params.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

# Allow both `python scripts/check_alignment.py` and `python -m scripts.check_alignment`.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get, load_config, path_of  # noqa: E402


PARTITIONS = ("train", "val", "test")


def _read(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check(cfg: dict) -> dict:
    processed = path_of(cfg, "paths.processed")
    dataset = _read(processed / "dataset.csv")
    splits = {name: _read(processed / f"{name}.csv") for name in PARTITIONS}

    minimums = {
        "train": int(get(cfg, "split.min_train_rows", 0)),
        "val": int(get(cfg, "split.min_val_rows", 0)),
        "test": int(get(cfg, "split.min_test_rows", 0)),
    }
    min_per_year = int(get(cfg, "split.min_rows_per_year", 0))
    errors: list[str] = []

    sizes = {name: len(rows) for name, rows in splits.items()}
    for name, minimum in minimums.items():
        if sizes[name] < minimum:
            errors.append(f"{name}: {sizes[name]} lignes < {minimum}")

    per_year = {
        name: dict(sorted(Counter(int(row["Year"]) for row in rows).items()))
        for name, rows in splits.items()
    }
    for name, counts in per_year.items():
        for year, count in counts.items():
            if count < min_per_year:
                errors.append(f"{name}/{year}: {count} lignes < {min_per_year}/an")

    keys: dict[tuple[str, str, str], str] = {}
    for name, rows in splits.items():
        for row in rows:
            key = (row["Area"], row["Item"], row["Year"])
            if key in keys:
                errors.append(f"clé dupliquée {key} dans {keys[key]} et {name}")
            keys[key] = name
    if len(keys) != len(dataset):
        errors.append(
            f"dataset.csv a {len(dataset)} lignes mais les partitions n'en contiennent que {len(keys)}"
        )

    configured = {
        name: set(get(cfg, f"split.{source}_years", []))
        for name, source in (("train", "train"), ("val", "val"), ("test", "test"))
    }
    for name, years in configured.items():
        if not years:
            continue
        present = set(per_year[name])
        if present - years:
            errors.append(f"{name}: années non configurées {sorted(present - years)}")
        if years - present:
            errors.append(f"{name}: années configurées absentes {sorted(years - present)}")
    if configured["train"] and configured["val"] and configured["test"]:
        if not (
            max(configured["train"]) < min(configured["val"])
            and max(configured["val"]) < min(configured["test"])
        ):
            errors.append("périodes train/val/test non strictement ordonnées")

    return {
        "ok": not errors,
        "errors": errors,
        "dataset_rows": len(dataset),
        "sizes": sizes,
        "minimums": minimums,
        "min_rows_per_year": min_per_year,
        "per_year": per_year,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    result = check(cfg)
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
