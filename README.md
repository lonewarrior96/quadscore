# quadscore

[![CI](https://github.com/lonewarrior96/quadscore/actions/workflows/ci.yml/badge.svg)](https://github.com/lonewarrior96/quadscore/actions/workflows/ci.yml)
[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10 | 3.11 | 3.12 | 3.13](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)
<!-- TODO after the first PyPI release:
[![PyPI](https://img.shields.io/pypi/v/quadscore.svg)](https://pypi.org/project/quadscore/)
-->

**Tilt a scanned page by 3° and an OCR engine that returns straight boxes loses about 0.09 word
F1; the same engine returning 4-point polygons loses about 0.02 (docTR, 50 FUNSD pages).**
`quadscore` measures that for any engine: one box format, one set of metrics, clean and tilted pages.

- **Why:** every OCR engine reports boxes its own way (straight or rotated, pixels or fractions,
  words or lines), so comparing engines usually means writing a new converter and a new scorer.
- **What:** adapters for five engines (docTR in two modes), detection P/R/F1 at several IoU thresholds, word accuracy,
  CER, reading order, and the score drop on rotated or sheared copies of each page.
- **Honest by design:** undefined ratios are `n/a`, not 1.0; every metric has hand-worked tests;
  raw per-page counts for every published number are in [`docs/results/`](docs/results/).

<p align="center">
  <img src="https://raw.githubusercontent.com/lonewarrior96/quadscore/main/docs/assets/robustness.png"
       alt="Dot plot: word F1 at IoU 0.5 per OCR engine on original FUNSD pages and on the worst of rotate ±3° and shear 3°. The docTR polygon mode and PaddleOCR (with tilted word boxes) lose least; docTR with straight boxes loses most." width="760">
</p>

## Quickstart

```bash
git clone https://github.com/lonewarrior96/quadscore && cd quadscore
python -m venv .venv && . .venv/bin/activate
pip install -e .                      # the core only: no OCR engine, installs in seconds
brew install tesseract                # or: sudo apt install tesseract-ocr

quadscore engines                     # which engines are installed
quadscore run --engine tesseract --dataset synthetic   # no download needed
quadscore compare results/*.json      # Markdown table (or --format json)
```

Then add the engines you care about (each is an optional extra; docTR and EasyOCR pull in
PyTorch) and score real pages:

```bash
pip install -e '.[doctr,rapidocr,easyocr]'
quadscore run --engine doctr --dataset funsd --limit 50 \
    --perturb rotate+3 rotate-3 shear+3   # FUNSD is fetched on first use (~17 MB)
```

Once quadscore is on PyPI (not yet), the clone is optional:

```bash
pip install quadscore                 # or e.g. pip install 'quadscore[doctr,rapidocr]'
```

`run` writes one JSON file per engine (per-page counts for every variant and IoU threshold) and
prints a summary table. `compare` builds the table from any number of those files. On the
synthetic pages, F1 at IoU 0.75 stays well below 1 even when every word is read: the ground
truth is the font's text box plus 2 px, and each engine draws its own box tightness.

## Results (local CPU run, small sample)

All 50 pages of the FUNSD test split, word level, default models and settings except where the
conversion table says otherwise, one Apple M5 Pro laptop CPU (Python 3.12, no GPU), run with
`scripts/benchmark.sh`. Each page was also scored rotated by +3° and −3° and sheared by +3°.
FUNSD is non-commercial; see [Datasets](#datasets) for its terms.

| Engine | Version | Dataset | Pages | P@0.5 | R@0.5 | F1@0.5 | F1@0.75 | Word acc | CER (matched) | Order τ | s/page |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tesseract | 5.5.3 | funsd/test | 50 | 0.555 | 0.456 | 0.501 | 0.095 | 0.341 | 0.107 | 0.967 | 0.46 |
| rapidocr | 3.10.0 | funsd/test | 50 | 0.731 | 0.681 | 0.705 | 0.154 | 0.614 | 0.029 | 0.979 | 1.19 |
| doctr | 1.2.0 | funsd/test | 50 | 0.851 | 0.819 | 0.835 | 0.368 | 0.702 | 0.044 | 0.996 | 3.28 |
| doctr-poly | 1.2.0 | funsd/test | 50 | 0.886 | 0.852 | 0.868 | 0.462 | 0.713 | 0.055 | 0.996 | 12.17 |
| easyocr | 1.7.2 | funsd/test | 50 | 0.859 | 0.615 | 0.717 | 0.293 | 0.298 | 0.214 | 0.968 | 2.18 |
| paddleocr | 3.8.0 | funsd/test | 50 | 0.763 | 0.714 | 0.738 | 0.151 | 0.637 | 0.034 | 0.981 | 9.08 |

Robustness (same pages rotated or sheared; ground truth moved by the same matrix):

| Engine | F1@0.5 original | rotate+3 | rotate-3 | shear+3 | Worst Δ |
|---|---|---|---|---|---|
| tesseract | 0.501 | 0.502 | 0.473 | 0.502 | -0.028 |
| rapidocr | 0.705 | 0.634 | 0.650 | 0.699 | -0.071 |
| doctr | 0.835 | 0.739 | 0.750 | 0.827 | -0.095 |
| doctr-poly | 0.868 | 0.846 | 0.846 | 0.861 | -0.023 |
| easyocr | 0.717 | 0.672 | 0.674 | 0.711 | -0.045 |
| paddleocr | 0.738 | 0.725 | 0.722 | 0.731 | -0.016 |

**Takeaway:** if your pages can arrive tilted, box shape matters as much as the model: the same
docTR models lose a quarter as much F1 to a 3° tilt when they return polygons. Polygons alone
are only as good as the word boxes they are built from: see PaddleOCR below.

What the run shows, without reading more into it than 50 pages of one kind of document (noisy
scanned forms) allow; treat it as a smoke test of the method, not a leaderboard:

- Straight boxes pay for rotation. Rotating the page by 3° costs docTR with straight boxes
  about 0.09 F1; the same docTR models with 4-point polygons (`doctr-poly`) lose about 0.02.
  Tesseract barely moves, but it starts from a much lower F1.
- PaddleOCR shows that "returns 4-point boxes" is not enough. PaddleOCR 3.x finds the line with a
  rotated quad, but then cuts that line into word boxes in `cal_ocr_word_box`
  (`paddlex/inference/pipelines/components/common/cal_ocr_word_box.py`) from the quad's
  axis-aligned corner coordinates, so every `text_word_region` box is upright. On a page tilted by 3°
  those upright boxes no longer cover the tilted words, and a first version of our adapter that
  took them as given scored F1 0.69 on the original pages but 0.255 (rotate+3) and 0.241 (rotate-3);
  the number of predicted words hardly changed. On three pages we checked, the line quads
  (`rec_polys`) were tilted by about 3° while the word boxes had a tilt of exactly 0. The adapter now
  places PaddleOCR's own token positions along the line quad, so word boxes follow the baseline;
  that gives the row above (0.738 original, 0.725 and 0.722 rotated). The fix is ours, not
  PaddleOCR's, and it uses only PaddleOCR's outputs; its raw word boxes on tilted lines remain
  upright. The original-page F1 also rose (0.690 to 0.738), since scanned forms are slightly
  skewed already.
- EasyOCR has the highest precision here (0.86) but low recall (0.62) and the lowest word accuracy
  (0.30), and loses little to tilt.
- docTR's polygon mode also scores higher on the unrotated pages here, at about 4× the time per
  page.
- F1 at IoU 0.75 is far below F1 at 0.5 for every engine. FUNSD's hand-drawn word boxes and
  each engine's own box tightness disagree. The stricter threshold measures that agreement as
  much as detection quality.
- Reading order inside FUNSD entities is nearly perfect for all engines (τ ≥ 0.97). Entities
  are short, so this metric says little on FUNSD.

## Why not an existing scorer?

- [`doctr.utils.metrics`](https://github.com/mindee/doctr/blob/main/doctr/utils/metrics.py)
  scores box or polygon arrays you pass in; it does not run other engines, convert their output,
  score reading order or perturb pages.
- [dinglehopper](https://github.com/qurator-spk/dinglehopper) (used in OCR-D workflows) compares
  text (CER/WER) from PAGE, ALTO or plain text; it does not score box geometry.
- The ICDAR Robust Reading evaluation scripts score one submission file in one challenge's
  format; turning each engine's output into that format is left to you.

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
| `easyocr` | pixel 4-point boxes per text region; `width_ths=0` so regions stay words (the default 0.5 merges words into lines) | ÷ page size |
| `paddleocr` | pixel 4-point boxes per token (`return_word_box=True`); punctuation is split off words | token boxes re-placed along the line's own quad (`rec_polys`), because PaddleOCR's are upright; tokens joined at whitespace (first token's left corners, last token's right corners), ÷ page size; unwarping and page-orientation correction off, because they return coordinates in a corrected image |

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

## Add your engine

An adapter is one small file: a pure function from the engine's raw output to `list[Word]`, and
a class with `info` and `recognize(image)`. Register it in `ENGINES`, add an optional extra, and
test the conversion on a few lines of recorded output, so CI never needs the engine.
[CONTRIBUTING.md](CONTRIBUTING.md#add-an-engine) has the checklist; the
[EasyOCR adapter](src/quadscore/engines/easyocr_engine.py) is a 50-line example.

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
scripts/benchmark.sh       # the README results (all engines x 50 FUNSD pages x 4 variants)
scripts/benchmark.sh easyocr paddleocr   # or only some engines
python scripts/make_chart.py   # the chart above, from docs/results/ (needs matplotlib)
```

PaddleOCR pins its own numpy and OpenCV builds; `scripts/benchmark.sh` runs it from a separate
`.venv-paddle` (`pip install -e '.[paddleocr]'` there).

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

Upstream pull requests by quadscore's author (not independent work) on the same topic: docTR
[#2258](https://github.com/mindee/doctr/pull/2258) (export layout regions as straight boxes with
`export_as_straight_boxes`) and RapidOCR [#792](https://github.com/RapidAI/RapidOCR/pull/792)
(a benchmark command for OCR speed).

## Licence

Apache-2.0 for the code. Datasets keep their own terms (see above); the FUNSD-derived files in
`docs/results/` are covered by FUNSD's non-commercial terms.
