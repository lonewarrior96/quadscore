# quadscore

Compare OCR and text-detection **geometry** across engines on public document pages.

Every engine reports boxes its own way: straight boxes or rotated polygons, pixel or relative
coordinates, words or lines, in its own order. `quadscore` converts them all to one format
(a word with text, confidence and a 4-point polygon in relative page coordinates) and scores
them the same way: detection precision/recall/F1 at several IoU thresholds, word accuracy, CER,
reading order, and how much each score drops when the page is rotated or sheared by a few degrees.

Engines in v0.1: [docTR](https://github.com/mindee/doctr) (straight boxes and 4-point polygons),
[RapidOCR](https://github.com/RapidAI/RapidOCR) and [Tesseract](https://github.com/tesseract-ocr/tesseract).

## Quickstart

```bash
pip install -e '.[doctr,rapidocr]'   # engines are optional extras
brew install tesseract                # or: apt install tesseract-ocr

quadscore engines                     # which engines are installed
quadscore run --engine tesseract --dataset synthetic   # no download needed
quadscore run --engine doctr --dataset funsd --limit 50 \
    --perturb rotate+3 rotate-3 shear+3   # FUNSD is fetched on first use (~17 MB)
quadscore compare results/*.json      # Markdown table (or --format json)
```

`run` writes one JSON file per engine (per-page counts for every variant and IoU threshold) and
prints a summary table. `compare` builds the table from any number of those files.

## Results (local CPU run, small sample)

All 50 pages of the FUNSD test split, word level, default models and settings, one Apple M5 Pro
laptop CPU (Python 3.12, no GPU), run with `scripts/benchmark.sh` on 2026-12-04. Each page was
also scored rotated by +3° and −3° and sheared by +3°. This is a small sample on one kind of
document (noisy scanned forms); treat it as a smoke test of the method, not a leaderboard. Raw
per-page counts are in [`docs/results/`](docs/results/). Those files are derived from FUNSD and fall
under FUNSD's non-commercial terms, not under this project's Apache-2.0 licence.

| Engine | Version | Dataset | Pages | P@0.5 | R@0.5 | F1@0.5 | F1@0.75 | Word acc | CER (matched) | Order τ | s/page |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tesseract | 5.5.3 | funsd/test | 50 | 0.555 | 0.456 | 0.501 | 0.095 | 0.341 | 0.107 | 0.967 | 0.46 |
| rapidocr | 3.10.0 | funsd/test | 50 | 0.731 | 0.681 | 0.705 | 0.154 | 0.614 | 0.029 | 0.979 | 1.19 |
| doctr | 1.2.0 | funsd/test | 50 | 0.851 | 0.819 | 0.835 | 0.368 | 0.702 | 0.044 | 0.996 | 3.28 |
| doctr-poly | 1.2.0 | funsd/test | 50 | 0.886 | 0.852 | 0.868 | 0.462 | 0.713 | 0.055 | 0.996 | 12.17 |

Robustness (same pages rotated or sheared; ground truth moved by the same matrix):

| Engine | F1@0.5 original | rotate+3 | rotate-3 | shear+3 | Worst Δ |
|---|---|---|---|---|---|
| tesseract | 0.501 | 0.502 | 0.473 | 0.502 | -0.028 |
| rapidocr | 0.705 | 0.634 | 0.650 | 0.699 | -0.071 |
| doctr | 0.835 | 0.739 | 0.750 | 0.827 | -0.095 |
| doctr-poly | 0.868 | 0.846 | 0.846 | 0.861 | -0.023 |

- funsd: FUNSD forms, word boxes. FUNSD terms of use: non-commercial, research and educational purposes only (https://guillaumejaume.github.io/FUNSD/work/).

What the run shows, without reading more into it than 50 pages allow:

- Straight boxes pay for rotation. Rotating the page by 3° costs docTR with straight boxes
  about 0.09 F1; the same docTR models with 4-point polygons (`doctr-poly`) lose about 0.02.
  Tesseract barely moves, but it starts from a much lower F1.
- docTR's polygon mode also scores higher on the unrotated pages here, at about 4× the time per
  page.
- F1 at IoU 0.75 is far below F1 at 0.5 for every engine. FUNSD's hand-drawn word boxes and
  each engine's own box tightness disagree. The stricter threshold measures that agreement as
  much as detection quality.
- Reading order inside FUNSD entities is nearly perfect for all engines (τ ≥ 0.97). Entities
  are short, so this metric says little on FUNSD.


## The common format

```python
Word(text="Total", polygon=((x0, y0), (x1, y1), (x2, y2), (x3, y3)), confidence=0.97)
```

- Polygon corners are relative to the page: `x / width`, `y / height`. Straight boxes become
  four corners, clockwise from top-left.
- IoU is computed on the convex hull of the four corners, so corner order does not matter.
  IoU is the same in relative and pixel coordinates.
- Words are kept in the engine's output order; that order is what reading order is scored on.

| Engine | What it returns | Conversion |
|---|---|---|
| `doctr` | relative straight boxes per word (`assume_straight_pages=True`) | box → 4 corners |
| `doctr-poly` | relative 4-point polygons per word (`assume_straight_pages=False`) | as is |
| `rapidocr` | pixel 4-point word boxes (`return_word_box=True`) | ÷ page size |
| `tesseract` | pixel straight word boxes (TSV, level 5) | box → 4 corners, ÷ page size |

## Metrics

All counts are summed over pages first, then turned into scores (micro-average).

- **Matching**: greedy one-to-one. Pairs with IoU ≥ threshold are taken in order of
  descending IoU; ties go to the lower index. This is the usual ICDAR-style protocol; it is not
  an optimal assignment, which can match a few more words in crowded regions.
- **Detection**: precision = matched / predicted, recall = matched / ground truth, F1.
  Default thresholds 0.5 and 0.75.
- **Word accuracy**: matched words whose text is exactly equal (case-sensitive), over
  ground-truth words. End-to-end precision uses predicted words as the denominator.
- **CER (matched)**: edit distance over ground-truth characters, **matched pairs only**. Missed
  words do not add to CER; they show up in recall and word accuracy.
- **Reading order**: Kendall's τ = (C − D) / (C + D) over pairs of matched words, comparing the
  ground-truth order with the engine's output order. Pairs are compared only inside one
  ground-truth group, because a dataset may not define an order between groups (FUNSD orders
  words inside an entity, not the entities on a page).
- **Robustness**: the page is rotated or sheared with one affine matrix; the same matrix moves
  the ground-truth polygons, so an axis-aligned word becomes a rotated quadrilateral. The canvas
  grows to fit, nothing is cropped. A test checks that ink and polygons stay within 0.25 px.
- A ratio with a zero denominator is reported as `n/a`, never as a perfect score.

## Datasets

| Name | Pages | Ground truth | Terms |
|---|---|---|---|
| `funsd` | 50 test / 149 train scanned forms | word boxes, text, entity groups | Non-commercial, research and educational use only ([terms](https://guillaumejaume.github.io/FUNSD/work/)). Downloaded from the authors' site on demand, SHA-256 checked, cached in `~/.cache/quadscore` (override with `QUADSCORE_CACHE`); never redistributed here. Cite Jaume et al., ICDAR-OST 2019. |
| `synthetic` | generated | exact word boxes | Generated at run time with Pillow's bundled font; part of this project (Apache-2.0). |

## Development

```bash
pip install -e '.[dev]'
ruff check . && ruff format --check .
mypy
pytest -m "not engine"     # unit tests, no OCR engine needed (what CI runs)
pytest -m engine           # each installed engine reads a synthetic page
scripts/benchmark.sh       # the README results (4 engines x 50 FUNSD pages x 4 variants)
```

Every metric has hand-worked test cases with the arithmetic in comments
(`tests/test_metrics.py`, `tests/test_geometry.py`, `tests/test_transforms.py`).

## Limitations

- Word level only. Line-level and character-level geometry are not scored.
- FUNSD has straight word boxes, so on the original pages a straight-box engine is not
  penalised; the rotate/shear variants are where polygon output matters.
- Exact text match is strict: punctuation attached differently (`"Date:"` vs `"Date"` `":"`)
  counts as a detection mismatch or a text error. No normalisation is applied.
- Engines run with their default models and settings; numbers say little about what each engine
  can do when tuned.
- Timing is wall-clock on one machine, single process, after the model is loaded.

## Related work

The author's upstream pull requests on the same topic: docTR
[#2258](https://github.com/mindee/doctr/pull/2258) (export layout regions as straight boxes with
`export_as_straight_boxes`) and RapidOCR [#792](https://github.com/RapidAI/RapidOCR/pull/792)
(a benchmark command for OCR speed).

## Licence

Apache-2.0 for the code. Datasets keep their own terms (see above); the FUNSD-derived files in
`docs/results/` are covered by FUNSD's non-commercial terms.
