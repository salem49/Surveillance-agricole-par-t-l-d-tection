PYTHON ?= python
CONFIG ?= configs/params.yaml

.PHONY: all pipeline sample fixtures test lint clean

all: sample test

pipeline:
	$(PYTHON) -m src.pipeline --config $(CONFIG)

sample: fixtures
	$(PYTHON) -m src.pipeline --config configs/params.sample.yaml --offline

fixtures:
	$(PYTHON) scripts/make_sample_data.py

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests scripts --select E,F --ignore E501

clean:
	$(PYTHON) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['data/interim', 'data/processed', 'reports', 'manifests', '.pytest_cache', 'tests/fixtures/build']]"
