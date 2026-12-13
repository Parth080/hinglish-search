# Short names for common steps. Run `make help` to list them.
HS := .venv/bin/hs
PY := .venv/bin/python
PROXIES := hinglish_top patle

.PHONY: help install test lint corpus proxy baselines report rerun annotate gate demo

help:
	@grep -E '^[a-z-]+:.*## ' Makefile | sed 's/:.*## /\t/'

install: ## Install every dependency into .venv
	uv sync --all-extras

test: ## Run the test suite
	$(PY) -m pytest

lint: ## Check style
	.venv/bin/ruff check src tests
	.venv/bin/ruff format --line-length 100 --check src tests

corpus: ## Collect documents and build the corpus
	$(HS) corpus fetch
	$(HS) corpus build

proxy: ## Fetch the stand-in query sets written by people
	$(HS) proxy fetch

baselines: ## Score every baseline that can run here, on the proxy dev splits only
	$(HS) eval baselines --set hinglish_top --split dev
	$(HS) eval baselines --set patle --split dev

report: ## Write the proxy reports and charts
	$(HS) eval report --set hinglish_top --split dev
	$(HS) eval report --set patle --split dev

rerun: corpus proxy baselines report ## Everything that needs no person

annotate: ## Start the app for writing and judging test queries (needs people)
	$(HS) annotate serve

gate: ## Say whether the human test set may be published as a benchmark
	$(HS) testset gate --set testset

demo: ## Start the side-by-side demo
	$(HS) demo
