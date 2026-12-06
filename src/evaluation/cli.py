from __future__ import annotations

import argparse
import json

from src.config import load_config
from src.evaluation.engine import evaluate


def main(argv=None):
    parser = argparse.ArgumentParser(description="Évaluation finale Tâche 4 sur le test verrouillé")
    parser.add_argument("--config", default="configs/params.yaml")
    parser.add_argument("--smoke-test-only", action="store_true", help="Autorise uniquement le profil synthétique de tests")
    args = parser.parse_args(argv)
    print(json.dumps(evaluate(load_config(args.config), args.smoke_test_only), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
