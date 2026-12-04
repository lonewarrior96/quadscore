from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from quadscore.datasets.synthetic import synthetic_pages
from quadscore.metrics import Counts, Scores
from quadscore.report import load_run, markdown, summary_rows
from quadscore.runner import run_engine
from quadscore.transforms import Perturbation, perturb_page
from tests.conftest import OracleEngine


def _run(engine: OracleEngine, perturbations: list[Perturbation] | None = None) -> dict[str, Any]:
    return run_engine(
        engine,
        synthetic_pages(2),
        dataset="synthetic",
        split="test",
        thresholds=(0.5, 0.75),
        perturbations=perturbations or [],
    )


def test_perfect_engine_scores_one_everywhere() -> None:
    pages = synthetic_pages(2)
    rot = Perturbation("rotate", 3)
    engine = OracleEngine(pages + [perturb_page(p, rot) for p in pages])
    result = _run(engine, [rot])
    assert [v["name"] for v in result["variants"]] == ["original", "rotate+3"]
    assert result["dataset"]["n_pages"] == 2
    for variant in result["variants"]:
        assert len(variant["pages"]) == 2
        for key in ("0.5", "0.75"):
            s = Scores.from_counts(Counts.from_dict(variant["counts"][key]))
            assert (s.f1, s.word_accuracy, s.kendall_tau) == (1.0, 1.0, 1.0)
            assert s.cer == 0.0


def test_page_counts_sum_to_totals() -> None:
    result = _run(OracleEngine(synthetic_pages(2), drop_every=3))
    v = result["variants"][0]
    summed = Counts()
    for page in v["pages"]:
        summed = summed + Counts.from_dict(page["counts"]["0.5"])
    assert summed == Counts.from_dict(v["counts"]["0.5"])


def test_dropping_every_third_word_gives_known_recall() -> None:
    pages = synthetic_pages(2)
    n = sum(len(p.words) for p in pages)
    kept = sum(len([i for i in range(len(p.words)) if (i + 1) % 3]) for p in pages)
    result = _run(OracleEngine(pages, drop_every=3))
    s = Scores.from_counts(Counts.from_dict(result["variants"][0]["counts"]["0.5"]))
    assert s.precision == 1.0
    assert s.recall == pytest.approx(kept / n)


def test_reversed_output_order_gives_tau_minus_one() -> None:
    result = _run(OracleEngine(synthetic_pages(2), reverse=True))
    s = Scores.from_counts(Counts.from_dict(result["variants"][0]["counts"]["0.5"]))
    assert s.f1 == 1.0
    assert s.kendall_tau == -1.0


def test_engine_that_ignores_rotation_loses_f1() -> None:
    # The oracle only knows the original images, so it returns nothing for rotated pages.
    result = _run(OracleEngine(synthetic_pages(2)), [Perturbation("rotate", 3)])
    rows = summary_rows([result])
    assert rows[0]["f1"] == 1.0
    assert rows[0]["perturbed_f1"] == {"rotate+3": 0.0}


def test_markdown_table_has_expected_rows(tmp_path: Path) -> None:
    result = _run(OracleEngine(synthetic_pages(2)), [Perturbation("shear", 2)])
    path = tmp_path / "run.json"
    path.write_text(json.dumps(result))
    md = markdown(summary_rows([load_run(path)]))
    lines = md.splitlines()
    assert lines[0].startswith(
        "| Engine | Version | Dataset | Pages | P@0.5 | R@0.5 | F1@0.5 | F1@0.75 |"
    )
    assert (
        "| oracle | 0 | synthetic/test | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 "
        "| 1.000 |" in md
    )
    assert "| oracle | 1.000 | 0.000 | -1.000 |" in md


def test_load_run_rejects_other_json(tmp_path: Path) -> None:
    path = tmp_path / "x.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="quadscore-run/1"):
        load_run(path)


def test_summary_rows_rejects_missing_threshold() -> None:
    with pytest.raises(ValueError, match=r"IoU 0\.9"):
        summary_rows([_run(OracleEngine(synthetic_pages(2)))], iou=0.9)


def test_run_requires_a_threshold() -> None:
    with pytest.raises(ValueError, match="threshold"):
        run_engine(OracleEngine([]), [], dataset="d", split="s", thresholds=())


def test_markdown_empty() -> None:
    assert markdown([]) == "_no runs_\n"


def test_zero_page_run_is_an_error_not_a_perfect_score() -> None:
    with pytest.raises(ValueError, match="no pages"):
        run_engine(OracleEngine([]), [], dataset="funsd", split="test")


def test_duplicate_perturbations_are_rejected() -> None:
    p = Perturbation("rotate", 3)
    with pytest.raises(ValueError, match="duplicate"):
        run_engine(OracleEngine([]), [], dataset="d", split="s", perturbations=[p, p])


def test_silent_engine_shows_na_precision_not_perfect() -> None:
    result = run_engine(
        OracleEngine([]), synthetic_pages(1), dataset="synthetic", split="test", thresholds=(0.5,)
    )
    md = markdown(summary_rows([result]))
    assert "| oracle | 0 | synthetic/test | 1 | n/a | 0.000 | 0.000 |" in md


def test_markdown_states_dataset_terms() -> None:
    md = markdown(summary_rows([_run(OracleEngine(synthetic_pages(2)))]))
    assert "- synthetic: Generated pages" in md
