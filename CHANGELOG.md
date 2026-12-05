# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-05

### Added
- EasyOCR adapter (`--engine easyocr`, extra `quadscore[easyocr]`). Runs with `width_ths=0` so
  boxes stay at word level; EasyOCR's default merges neighbouring words into line boxes.
- PaddleOCR 3.x adapter (`--engine paddleocr`, extra `quadscore[paddleocr]`). Uses
  `return_word_box=True` and joins PaddleOCR's tokens back into whitespace-separated words
  (it splits punctuation off words). Document unwarping and page-orientation correction are off,
  because they return coordinates in a corrected image rather than the input image.
- FUNSD results for both new engines in `docs/results/` and the README.
- PaddleOCR word boxes follow tilted lines. PaddleOCR 3.x cuts each (rotated) line quad into
  upright word boxes, which scored F1 0.255 and 0.241 on pages rotated by +3° and -3° (0.690
  upright). The adapter places PaddleOCR's token positions along the line quad (`rec_polys`)
  instead: 0.725 and 0.722 rotated, 0.738 original.
- `docs/maintainer/release-v0.2.0.md`: the release steps.
- `scripts/make_chart.py`: the README chart, drawn from `docs/results/`.
- `scripts/benchmark.sh` takes a list of engines and runs PaddleOCR from its own virtualenv.
- `py.typed` marker: the package ships its type hints.
- CONTRIBUTING.md, issue templates (bug, new engine), a pull request template, this changelog.

### Changed
- Command line: starts in well under a second (engine imports are lazy), every option has help text, `compare` with no result files says what to run first, and synthetic runs print a note that strict-IoU F1 below 1 is box tightness.
- README leads with the main finding and a quickstart from a fresh clone.
- The sdist no longer includes `docs/` or `.github/`; the FUNSD-derived result files stay in the
  repository only.

## [0.1.0] - 2026-12-04

### Added
- One word format (text, confidence, 4-point polygon in relative page coordinates).
- Adapters for docTR (straight boxes and polygons), RapidOCR and Tesseract.
- Detection P/R/F1 at several IoU thresholds, word accuracy, CER on matched words, reading order
  (Kendall's τ within ground-truth groups), and robustness to rotation and shear.
- FUNSD (downloaded on demand, SHA-256 checked) and synthetic datasets.
- `quadscore engines | download | run | compare` command line.

[0.2.0]: https://github.com/lonewarrior96/quadscore/compare/5a43b16...v0.2.0
[0.1.0]: https://github.com/lonewarrior96/quadscore/tree/5a43b16
