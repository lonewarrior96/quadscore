# Draft "good first issue" texts

Drafts only; not yet opened on GitHub. Each is meant to be one small pull request. Label all of
them `good first issue`, plus the label in brackets.

---

## 1. Add an adapter for Apple Vision text recognition (macOS only) [engine]

macOS ships a text recogniser (`VNRecognizeTextRequest`) reachable from Python through
`pyobjc-framework-Vision`. It returns, per text observation, a relative bounding box with the
origin at the **bottom-left**, and per candidate string a `boundingBoxForRange_error_` call that
gives word boxes.

Done when:
- `src/quadscore/engines/applevision_engine.py` converts a recorded observation list to
  `list[Word]`, flipping y (`y_top = 1 - y - h`), with a unit test on recorded values;
- the engine is registered as `apple-vision`, its `missing()` hint returns `None` only on macOS
  with the package installed, and an extra `applevision = ["pyobjc-framework-Vision>=10"]`
  exists;
- the real-engine test is skipped on other platforms.

## 2. Add the SROIE receipts dataset (test split) [dataset]

SROIE (ICDAR 2019 Robust Reading Challenge on Scanned Receipts OCR and Information Extraction)
has line-level boxes with text for 347 test receipts. Its terms of use must be checked on the
challenge site before any code lands: if they only allow downloading after registration, the
loader should read a local folder (`--data-dir`) instead of downloading, and say so.

Done when:
- `quadscore run --dataset sroie --data-dir <folder>` yields `Page` objects from the official
  `img/` + `box/` files (8 numbers + text per line → one 4-point polygon);
- the README dataset table states the terms and that boxes are **lines**, not words (which makes
  scores not comparable to FUNSD);
- a test builds a two-line fake folder in `tmp_path` and checks the parsed polygons.

## 3. Report a 95% bootstrap interval for F1 [metrics]

Fifty pages is a small sample; a confidence interval makes that visible. Per-page counts are
already in every result file (`variants[].pages[].counts`).

Done when:
- `quadscore.metrics` has `bootstrap_f1(page_counts, n=1000, seed=0) -> tuple[float, float]`
  that resamples pages with replacement and micro-averages each resample;
- `quadscore compare --ci` adds an `F1 95% CI` column;
- tests check that the interval is deterministic for a fixed seed, contains the point estimate,
  and collapses to one value when every page has identical counts.

## 4. Add a `--normalize` option for text matching [metrics]

Exact, case-sensitive text matching is strict on purpose, but users ask how much of the gap is
punctuation and case. Add an opt-in normalisation: Unicode NFKC, casefold, strip leading and
trailing punctuation.

Done when:
- `quadscore run --normalize` applies it to both ground truth and predictions before word
  accuracy and CER (detection is unchanged), and records `"normalize": true` in the result file;
- `compare` refuses to mix normalised and exact runs in one table, with a clear error;
- hand-worked tests cover `"Date:"` vs `"date"` and a full-width digit.

## 5. Add a `quadscore inspect` command that draws boxes on a page [cli]

When a score looks wrong, the first thing to do is look at the boxes. Add
`quadscore inspect --engine <name> --dataset <name> --page <id> --out page.png` that draws ground
truth in one colour, predictions in another, and marks unmatched words at IoU 0.5.

Done when:
- drawing uses Pillow only (no new dependency) and works on rotated variants
  (`--perturb rotate+3`);
- a test runs it with the oracle engine from `tests/conftest.py` on a synthetic page and checks
  the output image size and that some pixels have each colour;
- the README "Quickstart" mentions it in one line.
