# Common developer tasks. `make help` lists them.
#
# `make setup` uses uv when it is installed (exact versions from uv.lock, and uv
# fetches the Python in .python-version if you do not have it). Without uv it
# falls back to the standard venv + pip, e.g. `make setup PYTHON=python3.12`.
# Either way the environment lands in .venv/, so every other target is the same.

.DEFAULT_GOAL := help

VENV   := .venv
BIN    := $(VENV)/bin
PYTHON ?= python3
UV     := $(shell command -v uv 2>/dev/null)

.PHONY: help setup lint format typecheck test check doctor config eval-prompts setup-ragas eval-ragas setup-redteam eval-redteam clean

help: ## List available targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Create .venv and install the project with dev tools
ifdef UV
	uv sync --extra dev
else
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --quiet --upgrade pip
	$(BIN)/python -m pip install -e ".[dev]"
endif

lint: ## Lint and check formatting (changes nothing)
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format: ## Auto-format and apply safe lint fixes
	$(BIN)/ruff format .
	$(BIN)/ruff check --fix .

typecheck: ## Static type check of src/
	$(BIN)/mypy

test: ## Run the tests (offline, no credentials)
	$(BIN)/pytest

check: lint typecheck test ## Everything CI runs

doctor: ## Show which providers are selected and ready
	$(BIN)/rag-assistant doctor

eval-prompts: ## Compare the answer prompt versions on the 80 queries (needs Node.js 22.22+)
	$(BIN)/rag-assistant eval prompts

setup-ragas: ## Create .venv-ragas, the separate environment RAGAS runs in
ifdef UV
	uv venv --quiet --allow-existing .venv-ragas
	uv pip install --quiet --python .venv-ragas/bin/python -r evals/ragas/requirements.txt
else
	$(PYTHON) -m venv .venv-ragas
	.venv-ragas/bin/python -m pip install --quiet -r evals/ragas/requirements.txt
endif
	@.venv-ragas/bin/python -c "import ragas; print('RAGAS', ragas.__version__, 'is ready in .venv-ragas')"

eval-ragas: ## Measure the settings in effect with RAGAS on the 150 question-answer pairs
	$(BIN)/rag-assistant eval ragas

setup-redteam: ## Create .venv-redteam, the separate environment DeepTeam runs in
ifdef UV
	uv venv --quiet --allow-existing .venv-redteam
	uv pip install --quiet --python .venv-redteam/bin/python -r evals/redteam/requirements.txt
else
	$(PYTHON) -m venv .venv-redteam
	.venv-redteam/bin/python -m pip install --quiet -r evals/redteam/requirements.txt
endif
	@DEEPTEAM_TELEMETRY_OPT_OUT=YES DEEPEVAL_TELEMETRY_OPT_OUT=YES .venv-redteam/bin/python -W ignore -c "import importlib.metadata as m; import deepteam; print('DeepTeam', m.version('deepteam'), 'is ready in .venv-redteam')"

eval-redteam: ## Red-team the agent with the fixed attacks, guardrails off and on
	$(BIN)/rag-assistant eval redteam

config: ## Print the settings in effect
	$(BIN)/rag-assistant config show

clean: ## Remove caches and build output (keeps .venv and data)
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist
	find . -type d -name __pycache__ -not -path "./$(VENV)/*" -prune -exec rm -rf {} +
