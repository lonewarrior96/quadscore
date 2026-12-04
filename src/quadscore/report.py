"""Turn run files into comparison tables (Markdown or JSON)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from quadscore.datasets import DATASETS
from quadscore.metrics import Counts, Scores
from quadscore.runner import ORIGINAL, SCHEMA


def load_run(path: Path) -> dict[str, Any]:
    run: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if run.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} result file")
    return run


def _scores(variant: dict[str, Any], threshold: str) -> Scores | None:
    counts = variant["counts"].get(threshold)
    return Scores.from_counts(Counts.from_dict(counts)) if counts else None


def _variant(run: dict[str, Any], name: str) -> dict[str, Any] | None:
    return next((v for v in run["variants"] if v["name"] == name), None)


def summary_rows(runs: Sequence[dict[str, Any]], iou: float = 0.5) -> list[dict[str, Any]]:
    """One row per run: scores on the original pages at ``iou`` plus F1 per perturbation."""
    key = f"{iou:g}"
    rows = []
    for run in runs:
        original = _variant(run, ORIGINAL)
        if original is None:
            raise ValueError("run has no original variant")
        s = _scores(original, key)
        if s is None:
            raise ValueError(f"run {run['engine']['name']} has no counts at IoU {key}")
        n = run["dataset"]["n_pages"]
        strict = {t: _scores(original, t) for t in original["counts"] if t != key}
        row: dict[str, Any] = {
            "engine": run["engine"]["name"],
            "version": run["engine"]["version"],
            "dataset": f"{run['dataset']['name']}/{run['dataset']['split']}",
            "pages": n,
            "iou": iou,
            "precision": s.precision,
            "recall": s.recall,
            "f1": s.f1,
            "f1_at": {t: v.f1 for t, v in strict.items() if v is not None},
            "word_accuracy": s.word_accuracy,
            "cer": s.cer,
            "kendall_tau": s.kendall_tau,
            "seconds_per_page": original["seconds"] / n if n else None,
            "perturbed_f1": {},
        }
        for v in run["variants"]:
            if v["name"] != ORIGINAL:
                ps = _scores(v, key)
                row["perturbed_f1"][v["name"]] = ps.f1 if ps else None
        rows.append(row)
    return rows


def _fmt(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _table(header: list[str], body: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def markdown(rows: Sequence[dict[str, Any]]) -> str:
    if not rows:
        return "_no runs_\n"
    iou = rows[0]["iou"]
    extra = sorted({t for r in rows for t in r["f1_at"]}, key=float)
    header = ["Engine", "Version", "Dataset", "Pages", f"P@{iou:g}", f"R@{iou:g}", f"F1@{iou:g}"]
    header += [f"F1@{t}" for t in extra]
    header += ["Word acc", "CER (matched)", "Order τ", "s/page"]
    body = []
    for r in rows:
        body.append(
            [r["engine"], r["version"], r["dataset"], str(r["pages"])]
            + [_fmt(r[k]) for k in ("precision", "recall", "f1")]
            + [_fmt(r["f1_at"].get(t)) for t in extra]
            + [_fmt(r["word_accuracy"]), _fmt(r["cer"]), _fmt(r["kendall_tau"])]
            + [_fmt(r["seconds_per_page"], 2)]
        )
    out = _table(header, body) + "\n"
    perturbations = sorted({p for r in rows for p in r["perturbed_f1"]})
    if perturbations:
        header2 = ["Engine", f"F1@{iou:g} original", *perturbations, "Worst Δ"]
        body2 = []
        for r in rows:
            values = [r["perturbed_f1"].get(p) for p in perturbations]
            known = [v for v in values if v is not None]
            worst = min(known) - r["f1"] if known and r["f1"] is not None else None
            body2.append(
                [
                    r["engine"],
                    _fmt(r["f1"]),
                    *(_fmt(v) for v in values),
                    "n/a" if worst is None else f"{worst:+.3f}",
                ]
            )
        out += (
            "\nRobustness (same pages rotated or sheared; ground truth moved by the same matrix):"
            "\n\n"
        )
        out += _table(header2, body2) + "\n"
    datasets = sorted({r["dataset"].split("/")[0] for r in rows})
    out += "\n" + "\n".join(f"- {d}: {DATASETS.get(d, 'unknown dataset')}" for d in datasets) + "\n"
    return out
