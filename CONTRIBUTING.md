# Contributing to quadscore

Thanks for helping. Small, focused pull requests are easiest to review.

## Set up

```bash
git clone https://github.com/lonewarrior96/quadscore && cd quadscore
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
```

Before you open a pull request, run what CI runs (`.github/workflows/ci.yml`):

```bash
ruff check . && ruff format --check .
mypy
pytest -m "not engine"
```

`pytest -m engine` runs each installed engine on a synthetic page; engines that are not installed
are skipped.

## Ground rules

- **Tests first.** Every metric has hand-worked cases with the arithmetic in comments. New
  metrics and adapters need the same: a test that would fail without the change.
- **No engine needed for unit tests.** Adapter conversion is tested on recorded output shapes
  (a few lines copied from what the engine really returns), so CI never downloads a model.
- **Honest numbers.** Results in the README come from `scripts/benchmark.sh` runs whose raw files
  are in `docs/results/`. Do not edit numbers by hand, and say what a small sample cannot show.
- **Public datasets only, terms noted.** A new dataset must be downloadable from its authors,
  checksum-verified, cached outside the repo and never redistributed here. Put its licence or
  terms of use in the dataset table and in `DATASETS`.
- Python 3.10+, typed (`mypy --strict` passes), formatted with `ruff format`.

## Add an engine

1. `src/quadscore/engines/<name>_engine.py`:
   - a pure function that turns the engine's raw output into `list[Word]` (text, 4-point polygon
     relative to the page, confidence), in the engine's own order;
   - a class with `info: EngineInfo` and `recognize(image) -> list[Word]` that imports the engine
     inside `__init__` and raises `EngineUnavailable` with an install hint if it is missing.
2. Register it in `src/quadscore/engines/__init__.py` (`ENGINES`) with a cheap `missing` check.
3. Add an optional extra in `pyproject.toml` and the module to the mypy `ignore_missing_imports`
   list.
4. Tests in `tests/test_engines.py`: the conversion function on a recorded output, the missing
   hint, and the clear error when the package is absent. The real-engine test is parametrised
   over `ENGINES` already.
5. Add a row to the conversion table in the README. If you run the benchmark, commit the result
   file and say which machine it ran on.

## Commits and pull requests

Write commit messages that say why, not only what. Fill in the pull request template; link the
issue it closes. By contributing you agree that your contribution is licensed under Apache-2.0.
