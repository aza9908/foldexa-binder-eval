# AGENTS.md

foldexa-binder-eval is a Python package and CLI (`foldexa-binder-eval`, alias
`fbe`) that scores designed protein binders against a target on twelve
metrics (confidence, ipSAE, interface geometry, developability, refold RMSD)
and gives a PASS / FAIL / INCOMPLETE verdict per candidate.

## Layout

- `src/foldexa_binder_eval/` the package
  - `cli.py` click commands: `score`, `batch`, `profiles`, `metrics`
  - `pairing.py` matches a model to its confidence files and refold
  - `metrics.py` metric specs and `evaluate_candidate`
  - `confidence.py` reads AF2/AF3/ColabFold JSON and Boltz NPZ
  - `ipsae.py`, `interface.py`, `structure.py` the computations
  - `thresholds.py` YAML threshold profiles; shipped ones in `profiles/`
  - `report.py` table, CSV, JSON, HTML output
  - `adapters/` BoltzGen, RF3 and ipSAE-script helpers
- `tests/` pytest suite; fixtures are synthetic PDBs built in `conftest.py`
- `config/` local threshold overrides (searched before shipped profiles)
- `external/` git submodules of upstream tools (ipsae, bindcraft, boltzgen,
  rf3-foundry). Read-only reference code.
- `docs/` metric, threshold and pipeline docs; `scripts/` helper scripts

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
make install        # pip install -e ".[dev]"
make upstream       # ipsae + bindcraft submodules (~12 MB), optional
```

Without `external/ipsae`, the upstream reference tests in
`tests/test_ipsae.py` skip. CI fetches it and fails if they skip.

## Commands

- `make check` run before every commit: `ruff check src tests` + `pytest`
- `make lint` / `make test` the two halves
- `pytest -k <name>` one test; `pytest -k upstream -rs` the reference tests
- `foldexa-binder-eval --help` the CLI (`score`, `batch`, `profiles`, `metrics`)

CI is `.github/workflows/ci.yml`: ruff check and pytest on Python 3.10 to
3.13, plus a CLI smoke test. `ruff format` is not enforced: much of the code
is not formatter-clean, so do not run `ruff format` over the tree as part of
an unrelated change.

## Conventions

- Python >= 3.10, ruff rules E, F, W, I, UP, B, line length 100.
- Bug fixes come with a regression test that fails without the fix
  (see `tests/test_regressions.py`, `tests/test_pairing.py`).
- File pairing goes through `pairing.py`: exact job key and sample index,
  never substrings; ambiguity raises `AmbiguousMatchError`.
- Exit codes are part of the interface: `score` exits 0 on PASS and 1
  otherwise; `batch` exits 2 if any candidate could not be scored, else 0.
  The JSON report always has `designs`, `errors`, `profile`, `tool`.
- Threshold changes go in a profile YAML with a reason in `docs/thresholds.md`,
  not in code. Metric definitions live in `metrics.py` and `docs/metrics.md`;
  keep them in sync.
- Bump the version in both `pyproject.toml` and `src/foldexa_binder_eval/__init__.py`.

## Do not

- Edit anything under `external/` or move submodule pins without being asked.
- Change a shipped threshold in `src/foldexa_binder_eval/profiles/` as a side
  effect of another change.
- Commit generated output: `*.csv`, `*.html` (outside `docs/`),
  `binder_eval.*`, `results/` (all gitignored).
- Skip, delete or loosen tests to get green, or weaken the CI check that the
  upstream reference tests ran.
- Add secrets, tokens or network calls to tests.
