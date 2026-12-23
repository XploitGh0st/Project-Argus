# Project Argus developer commands. Needs GNU make (on Windows: Git Bash + `winget install
# ezwinports.make`, or run the commands below by hand).

PYTHON ?= python
VENV ?= .venv
ifeq ($(OS),Windows_NT)
VENV_PY := $(VENV)/Scripts/python.exe
else
VENV_PY := $(VENV)/bin/python
endif
# Use the venv's Python when it exists, otherwise whatever `python` is.
PY := $(if $(wildcard $(VENV_PY)),$(VENV_PY),$(PYTHON))
# CPU wheels of torch (the [ml] extra); avoids multi-GB CUDA downloads on Linux.
TORCH_INDEX ?= https://download.pytorch.org/whl/cpu
REPRO_ARGS ?=

.PHONY: help setup test test-all lint format golden reproduce-v1

help:
	@echo "make setup         create $(VENV) and install argus with [dev,ml] + pre-commit hooks"
	@echo "make test          fast tests (excludes @slow and @formal)"
	@echo "make test-all      all tests, including @slow and @formal"
	@echo "make lint          ruff check + ruff format --check"
	@echo "make format        ruff format + ruff check --fix"
	@echo "make golden        regenerate the DFG/CFG/digraph golden files (review the diff!)"
	@echo "make reproduce-v1  re-run Phase 1 from scratch, compare with results/v1/"

setup:
	$(PYTHON) -m venv $(VENV)
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -e ".[dev,ml]" --extra-index-url $(TORCH_INDEX)
	$(VENV_PY) -m pre_commit install

test:
	$(PY) -m pytest

test-all:
	$(PY) -m pytest -m ""

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

# Golden files change only through this target; review `git diff tests/fixtures/golden`.
# tests/fixtures/golden/v1/scan/ is NOT regenerated: it pins pre-restructure behaviour.
golden:
	$(PY) tests/fixtures/golden/make_golden_dfg.py
	$(PY) tests/fixtures/golden/make_golden_cfg.py
	$(PY) tests/fixtures/golden/make_golden_digraph.py
	git diff --stat -- tests/fixtures/golden tests/fixtures/ast_pkl

# Phase 1 from scratch (needs data/trusthub/raw, see data/trusthub/README.md, and [ml]).
# PYTHONHASHSEED=0 fixes the order of control_dep edges (see CHANGELOG.md).
reproduce-v1: export PYTHONHASHSEED = 0
reproduce-v1:
	$(PY) scripts/reproduce_v1.py $(REPRO_ARGS)
