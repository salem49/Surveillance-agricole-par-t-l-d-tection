PYTHON ?= python
CONFIG ?= configs/params.yaml

.PHONY: all pipeline sample fixtures test lint check-alignment train evaluate optimize analyze-optimization ablation aggregate error-analysis robustness xai select-model tuned-eval tuned-downstream task5 matrix demo clean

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

check-alignment:
	$(PYTHON) scripts/check_alignment.py --config $(CONFIG) --out reports/check_alignment.json

train:
	$(PYTHON) -m dvc repro train evaluate

optimize:
	$(PYTHON) -m src.training.optimize --config $(CONFIG)

analyze-optimization:
	$(PYTHON) -m src.training.optimize_analysis --config $(CONFIG)

ablation:
	$(PYTHON) -m src.ablation --config $(CONFIG)

aggregate:
	$(PYTHON) -m src.evaluation.aggregate \
		--summary reports/evaluation_summary.json \
		--out-json reports/partie_e_summary.json \
		--out-md reports/partie_e_table.md

error-analysis:
	$(PYTHON) -m src.evaluation.error_analysis --config $(CONFIG)

robustness:
	$(PYTHON) -m src.evaluation.robustness --config $(CONFIG)

xai:
	$(PYTHON) -m src.evaluation.explainability --config $(CONFIG)

select-model:
	$(PYTHON) -m src.evaluation.select_model --config $(CONFIG)

tuned-eval:
	$(PYTHON) -m src.evaluation.tuned_eval --config $(CONFIG) --mode train-eval

tuned-downstream:
	$(PYTHON) -m src.evaluation.tuned_eval --config $(CONFIG) --mode downstream

task5: optimize analyze-optimization tuned-eval ablation tuned-downstream

matrix:
	powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_task4_matrix.ps1

demo:
	$(PYTHON) src/demo.py --summary reports/tuned_eval/evaluation_summary.json --table reports/tuned_eval/partie_e_table.md --reports-dir reports/tuned_eval

clean:
	$(PYTHON) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['data/interim', 'data/processed', 'reports', 'manifests', '.pytest_cache', 'tests/fixtures/build']]"
