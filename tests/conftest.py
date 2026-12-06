import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def sample_cfg():
    pytest.importorskip("rasterio", reason="sample géospatial requis pour ces tests")
    from scripts.make_sample_data import main as make_sample
    from src.config import load_config

    make_sample()
    return load_config("configs/params.sample.yaml")


@pytest.fixture(scope="session")
def sample_run(sample_cfg):
    from src.pipeline import ALL_STEPS, run_pipeline

    status, payload = run_pipeline(sample_cfg, ALL_STEPS, offline=True, smoke_test_only=True)
    assert status == "success", payload.get("error")
    return payload["stages"]
