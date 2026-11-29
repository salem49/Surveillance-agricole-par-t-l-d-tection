import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_sample_data import main as make_sample  # noqa: E402
from src.config import load_config  # noqa: E402
from src.pipeline import ALL_STEPS, run_pipeline  # noqa: E402


@pytest.fixture(scope="session")
def sample_cfg():
    make_sample()
    return load_config("configs/params.sample.yaml")


@pytest.fixture(scope="session")
def sample_run(sample_cfg):
    status, payload = run_pipeline(sample_cfg, ALL_STEPS, offline=True)
    assert status == "success", payload.get("error")
    return payload["stages"]
