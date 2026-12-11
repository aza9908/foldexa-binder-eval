# Run `make check` before committing. It mirrors the lint and test steps in
# .github/workflows/ci.yml. Uses whatever `python` is active (a venv is
# expected): override with `make check PYTHON=.venv/bin/python`.
PYTHON ?= python

.PHONY: install upstream lint test check

install:
	$(PYTHON) -m pip install -e ".[dev]"

upstream:
	git submodule update --init --depth 1 -- external/ipsae external/bindcraft

lint:
	$(PYTHON) -m ruff check src tests

test:
	$(PYTHON) -m pytest

# `ruff format --check` is not part of check: most files do not match ruff's
# formatter today, and CI does not run it either. Reformat in a separate
# commit before adding it here.
check: lint test
