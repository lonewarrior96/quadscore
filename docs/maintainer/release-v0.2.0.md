# Releasing v0.2.0

Build backend is hatchling (`pyproject.toml`), so `uv build` makes the files and `uv publish`
uploads them. Nothing here has been run for you: no push, tag, release or upload has happened.
Show HN is planned for Tue 15 Dec 2026; do the PyPI upload at least a day earlier.

## 0. Check

```bash
cd ~/oss/quadscore && git checkout polish-1205 && git status --short   # expect a clean tree
.venv/bin/pytest -m "not engine" -q && .venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy
```

## 1. Push and merge

```bash
git push -u origin polish-1205
gh pr create --repo lonewarrior96/quadscore --base main --head polish-1205 --title "Release 0.2.0" --body "EasyOCR and PaddleOCR adapters, results, chart, CLI polish. See CHANGELOG."
# wait for CI to pass, then merge on GitHub (README chart URL points at main, so the merge must come before the launch)
git checkout main && git pull
```

## 2. Build and check in a clean venv

```bash
rm -rf dist && uv build                       # dist/quadscore-0.2.0.tar.gz and -py3-none-any.whl
uv venv /tmp/qs-clean && uv pip install --python /tmp/qs-clean/bin/python dist/quadscore-0.2.0-py3-none-any.whl
/tmp/qs-clean/bin/quadscore run --engine tesseract --dataset synthetic
```

## 3. Tag

```bash
git tag -a v0.2.0 -m "quadscore 0.2.0"
git push origin v0.2.0
```

## 4. GitHub release

```bash
gh release create v0.2.0 dist/* --repo lonewarrior96/quadscore --title "quadscore 0.2.0" \
  --notes-file <(sed -n '/^## \[0.2.0\]/,/^## \[0.1/p' CHANGELOG.md | sed '$d')
```

## 5. PyPI

Create a PyPI API token (project scope after the first upload; account scope for the first one).

```bash
UV_PUBLISH_TOKEN=pypi-... uv publish          # uploads dist/*
# optional dry run first: UV_PUBLISH_URL=https://test.pypi.org/legacy/ uv publish --token <testpypi token>
uv venv /tmp/qs-pypi && uv pip install --python /tmp/qs-pypi/bin/python quadscore && /tmp/qs-pypi/bin/quadscore --version
```

An uploaded version can never be replaced; if something is wrong, bump to 0.2.1.

## 6. After the upload

- Uncomment the PyPI badge in `README.md` and push to `main`.
- GitHub topics: ocr, document-ai, benchmark, evaluation, doctr, tesseract. Social preview image.
- Website: push the quadscore post (`_posts/2026-12-15-quadscore-straight-boxes-tilted-pages.md`,
  date 2026-12-15 18:00 +0530) on the day, not before.
- FUNSD results stay under FUNSD's non-commercial terms; keep the note in `docs/results/README.md`.
