"""Adapter conversion is tested on recorded output shapes, so no engine needs to be installed."""

from __future__ import annotations

import shutil
import sys

import pytest

from quadscore.datasets.synthetic import synthetic_pages
from quadscore.engines import ENGINES, EngineUnavailable, get_engine
from quadscore.engines.doctr_engine import geometry_to_quad, words_from_export
from quadscore.engines.rapidocr_engine import words_from_word_results
from quadscore.engines.tesseract_engine import parse_tsv
from quadscore.metrics import Scores, evaluate_page


def test_doctr_straight_and_polygon_geometry() -> None:
    assert geometry_to_quad(((0.1, 0.2), (0.3, 0.4))) == (
        (0.1, 0.2),
        (0.3, 0.2),
        (0.3, 0.4),
        (0.1, 0.4),
    )
    poly = ((0.1, 0.2), (0.3, 0.25), (0.29, 0.4), (0.09, 0.35))
    assert geometry_to_quad(poly) == poly
    with pytest.raises(ValueError, match="3 points"):
        geometry_to_quad(((0, 0), (1, 1), (2, 2)))


def test_doctr_export_is_flattened_in_order() -> None:
    page = {
        "blocks": [
            {
                "lines": [
                    {
                        "words": [
                            {"value": "Hello", "confidence": 0.9, "geometry": ((0, 0), (0.1, 0.1))},
                            {
                                "value": "world",
                                "confidence": 0.8,
                                "geometry": ((0.2, 0), (0.3, 0.1)),
                            },
                        ]
                    }
                ]
            },
            {
                "lines": [
                    {
                        "words": [
                            {"value": "!", "confidence": 1.0, "geometry": ((0.5, 0.5), (0.6, 0.6))}
                        ]
                    }
                ]
            },
        ]
    }
    words = words_from_export(page)
    assert [(w.text, w.confidence) for w in words] == [("Hello", 0.9), ("world", 0.8), ("!", 1.0)]


def test_rapidocr_word_results_to_relative_quads() -> None:
    word_results = (
        (
            ("Date", 0.99, [[10, 20], [50, 20], [50, 40], [10, 40]]),
            ("", 0.5, [[0, 0], [1, 0], [1, 1], [0, 1]]),
        ),
        (("x", 0.7, None),),
        (("Total", 0.8, [[100, 100], [200, 100], [200, 120], [100, 120]]),),
    )
    words = words_from_word_results(word_results, width=200, height=200)
    assert [w.text for w in words] == ["Date", "Total"]
    assert words[0].polygon == ((0.05, 0.1), (0.25, 0.1), (0.25, 0.2), (0.05, 0.2))
    assert words[1].confidence == 0.8


TSV = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
    "1\t1\t0\t0\t0\t0\t0\t0\t100\t50\t-1\t\n"
    "4\t1\t1\t1\t1\t0\t10\t10\t80\t10\t-1\t\n"
    "5\t1\t1\t1\t1\t1\t10\t10\t30\t10\t96.5\tHello\n"
    '5\t1\t1\t1\t1\t2\t50\t10\t40\t10\t88\t"quoted\n'
    "5\t1\t1\t1\t1\t3\t95\t10\t5\t10\t95\t \n"
)


def test_tesseract_tsv_keeps_word_rows_only() -> None:
    words = parse_tsv(TSV, width=100, height=50)
    assert [w.text for w in words] == ["Hello", '"quoted']
    assert words[0].polygon == ((0.1, 0.2), (0.4, 0.2), (0.4, 0.4), (0.1, 0.4))
    assert words[0].confidence == pytest.approx(0.965)


def test_missing_hints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert ENGINES["tesseract"].missing() == "install the tesseract binary"
    monkeypatch.setattr("importlib.util.find_spec", lambda _name: None)
    assert ENGINES["doctr"].missing() == "pip install 'quadscore[doctr]'"
    assert ENGINES["rapidocr"].missing() == "pip install 'quadscore[rapidocr]'"


def test_unknown_engine() -> None:
    with pytest.raises(ValueError, match="unknown engine"):
        get_engine("nope")


@pytest.mark.parametrize(
    ("engine", "module"),
    [("doctr", "doctr.models"), ("doctr-poly", "doctr.models"), ("rapidocr", "rapidocr")],
)
def test_missing_python_engine_is_a_clear_error(
    monkeypatch: pytest.MonkeyPatch, engine: str, module: str
) -> None:
    monkeypatch.setitem(sys.modules, module, None)  # makes `import module` raise ImportError
    with pytest.raises(EngineUnavailable, match="pip install 'quadscore\\["):
        get_engine(engine)


def test_missing_tesseract_binary_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(EngineUnavailable, match="tesseract binary"):
        get_engine("tesseract")


@pytest.mark.engine
@pytest.mark.parametrize("name", sorted(ENGINES))
def test_real_engine_reads_a_synthetic_page(name: str) -> None:
    page = synthetic_pages(1)[0]
    try:
        engine = get_engine(name)
    except EngineUnavailable as e:
        # `pytest -m engine` checks the engines that are installed; the extras are optional
        pytest.skip(str(e))
    preds = engine.recognize(page.image)
    s = Scores.from_counts(evaluate_page(page.words, preds, 0.5))
    # Clean black-on-white text: every engine should find most words and read most of them.
    assert s.f1 is not None
    assert s.f1 > 0.8, s
    assert s.word_accuracy is not None
    assert s.word_accuracy > 0.7, s
