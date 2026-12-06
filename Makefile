.PHONY: help setup test test-fast lint format spike data data-sample train eval tables clean

SHELL := /bin/bash
PYTHON := uv run python

help:
	@echo "SP500Vol-Bench: common tasks"
	@echo ""
	@echo "  setup           Install dependencies with uv"
	@echo "  test            Run the full test suite"
	@echo "  test-fast       Run the tests that need no GPU, network or long runtime"
	@echo "  lint            ruff (library and tests in full, scripts for errors only) + mypy"
	@echo "  format          ruff format (library and tests)"
	@echo ""
	@echo "  spike           Small end-to-end run: 5 firms x 1 year (needs the CRSP store)"
	@echo "  data-sample     Build the small sample dataset (needs the CRSP store)"
	@echo "  data            Full S&P 500 ingestion (EDGAR + CRSP market data + alignment + labels)"
	@echo ""
	@echo "  train MODEL=ID  Train a model (e.g. MODEL=C2_finbert_s3)"
	@echo "  eval RUN=ID     Evaluate a finished run"
	@echo ""
	@echo "  tables          Seed aggregates and the convergence check over results/runs/"
	@echo ""
	@echo "  clean           Remove caches and build artefacts"

# === Setup ===
setup:
	uv sync --extra dev --extra viz

# === Quality gates ===
test:
	uv run pytest tests/ -v

test-fast:
	uv run pytest tests/ -v -m "not slow and not gpu and not network"

# Same policy as CI: the library and tests get the full rule set; scripts/ is
# checked only for errors (undefined names, redefinitions, syntax) and never
# reformatted, because the analysis outputs are frozen.
lint:
	uv run ruff check src/ tests/
	uv run ruff check scripts/ --select F821,F811,E9
	uv run ruff format --check src/ tests/
	uv run mypy src/sp500vol/ || true

format:
	uv run ruff format src/ tests/
	uv run ruff check --fix src/ tests/

# === Data (needs the CRSP store built by scripts/ingest_wrds.py) ===
spike:
	$(PYTHON) scripts/run_spike.py

data-sample:
	$(PYTHON) scripts/build_dataset.py --config configs/data/sample.yaml

data:
	$(PYTHON) scripts/build_dataset.py --config configs/data/full.yaml

# === Experiments ===
train:
	@if [ -z "$(MODEL)" ]; then echo "Usage: make train MODEL=C2_finbert_s3"; exit 1; fi
	$(PYTHON) scripts/train.py --model $(MODEL)

eval:
	@if [ -z "$(RUN)" ]; then echo "Usage: make eval RUN=<run_id>"; exit 1; fi
	$(PYTHON) scripts/evaluate.py --run-id $(RUN)

# === Reporting ===
tables:
	$(PYTHON) scripts/analysis/aggregate_seeds.py
	$(PYTHON) scripts/analysis/check_convergence.py

# === Cleanup ===
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name '.pytest_cache' -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name '.ruff_cache' -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name '.mypy_cache' -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ *.egg-info/
