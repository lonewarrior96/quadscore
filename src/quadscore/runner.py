"""Run one engine over a dataset (and perturbed copies of it) and collect counts."""

from __future__ import annotations

import platform
import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from quadscore import __version__
from quadscore.engines.base import Engine
from quadscore.metrics import Counts, Scores, evaluate_page
from quadscore.transforms import Perturbation, perturb_page
from quadscore.types import Page

SCHEMA = "quadscore-run/1"
ORIGINAL = "original"


def _key(threshold: float) -> str:
    return f"{threshold:g}"


def run_engine(
    engine: Engine,
    pages: Iterable[Page],
    *,
    dataset: str,
    split: str,
    thresholds: Sequence[float] = (0.5, 0.75),
    perturbations: Sequence[Perturbation] = (),
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Return a JSON-ready result: per-variant, per-threshold counts (summed and per page)."""
    if not thresholds:
        raise ValueError("need at least one IoU threshold")
    names = [p.name for p in perturbations]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate perturbations: {names}")
    variants: dict[str, dict[str, Any]] = {
        name: {"name": name, "seconds": 0.0, "counts": {}, "pages": []}
        for name in [ORIGINAL, *(p.name for p in perturbations)]
    }
    totals = {name: {_key(t): Counts() for t in thresholds} for name in variants}
    n_pages = 0
    for page in pages:
        n_pages += 1
        jobs = [(ORIGINAL, page), *((p.name, perturb_page(page, p)) for p in perturbations)]
        for name, variant_page in jobs:
            start = time.perf_counter()
            preds = engine.recognize(variant_page.image)
            seconds = time.perf_counter() - start
            page_counts = {_key(t): evaluate_page(variant_page.words, preds, t) for t in thresholds}
            for k, c in page_counts.items():
                totals[name][k] = totals[name][k] + c
            variants[name]["seconds"] += seconds
            variants[name]["pages"].append(
                {
                    "id": page.id,
                    "seconds": round(seconds, 4),
                    "counts": {k: c.to_dict() for k, c in page_counts.items()},
                }
            )
            if progress:
                f1 = Scores.from_counts(page_counts[_key(thresholds[0])]).f1
                shown = "n/a" if f1 is None else f"{f1:.3f}"
                progress(f"{page.id} [{name}] {len(preds)} words, F1 {shown}, {seconds:.2f}s")
    if n_pages == 0:
        raise ValueError(f"dataset {dataset}/{split} yielded no pages")
    for name, v in variants.items():
        v["seconds"] = round(v["seconds"], 4)
        v["counts"] = {k: c.to_dict() for k, c in totals[name].items()}
    return {
        "schema": SCHEMA,
        "tool_version": __version__,
        "engine": {
            "name": engine.info.name,
            "version": engine.info.version,
            "options": dict(engine.info.options),
        },
        "dataset": {"name": dataset, "split": split, "n_pages": n_pages},
        "iou_thresholds": [float(t) for t in thresholds],
        "platform": {"python": platform.python_version(), "machine": platform.machine()},
        "variants": list(variants.values()),
    }
