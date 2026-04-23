.PHONY: install install-dev test lint typecheck train train-stage1 train-stage2 train-stage3 backtest evaluate clean

# ── Environment ────────────────────────────────────────────────────────────────
install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

# ── Quality ────────────────────────────────────────────────────────────────────
test:
	pytest tests/ -q --tb=short

test-fast:
	pytest tests/test_shapes.py tests/test_e2e_tiny.py -q --tb=short

lint:
	ruff check src/ scripts/ tests/

typecheck:
	mypy src/ --ignore-missing-imports

# ── Pipeline ───────────────────────────────────────────────────────────────────
env-check:
	python scripts/run_00_env_check.py

fetch:
	python scripts/run_01_fetch_data.py $(ARGS)

preprocess:
	python scripts/run_02_preprocess.py $(ARGS)

graph:
	python scripts/run_03_build_graph.py $(ARGS)

train-stage1:
	python scripts/run_04_stage1_tft.py $(ARGS)

train-stage2:
	python scripts/run_05_stage2_fusion.py $(ARGS)

train-stage3:
	python scripts/run_06_stage3_decision.py $(ARGS)

train: train-stage1 train-stage2 train-stage3

backtest:
	python scripts/run_07_backtest.py $(ARGS)

evaluate:
	python scripts/run_08_evaluate.py $(ARGS)

# Run full pipeline (supports make run ARGS="--from-step 04")
run:
	bash scripts/run_all.sh $(ARGS)

# ── Housekeeping ───────────────────────────────────────────────────────────────
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null; true
	rm -rf .ruff_cache .mypy_cache .pytest_cache
