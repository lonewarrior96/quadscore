"""Adapter conversion is tested on recorded output shapes, so no engine needs to be installed."""

from __future__ import annotations

import shutil
import sys

import pytest

from quadscore.datasets.synthetic import synthetic_pages
from quadscore.engines import ENGINES, EngineUnavailable, get_engine
from quadscore.engines.doctr_engine import geometry_to_quad, words_from_export
from quadscore.engines.easyocr_engine import words_from_readtext
from quadscore.engines.paddleocr_engine import words_from_word_tokens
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


def test_easyocr_readtext_to_relative_quads() -> None:
    # readtext() returns (pixel corners, text, confidence); corners may be numpy ints or floats,
    # and rotated ("free") boxes are 4 arbitrary corners.
    results: list[tuple[list[list[float]], str, float]] = [
        ([[10, 20], [50, 20], [50, 40], [10, 40]], "Date", 0.99),
        ([[0, 0], [1, 0], [1, 1], [0, 1]], "  ", 0.5),
        ([[100.0, 100.0], [200.0, 110.0], [198.0, 130.0], [98.0, 120.0]], "Total", 0.8),
    ]
    words = words_from_readtext(results, width=200, height=200)
    assert [w.text for w in words] == ["Date", "Total"]
    assert words[0].polygon == ((0.05, 0.1), (0.25, 0.1), (0.25, 0.2), (0.05, 0.2))
    assert words[1].polygon == ((0.5, 0.5), (1.0, 0.55), (0.99, 0.65), (0.49, 0.6))
    assert words[1].confidence == 0.8


def _box(x0: float, x1: float, y0: float = 10, y1: float = 20) -> tuple[tuple[float, float], ...]:
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def test_paddleocr_tokens_are_rejoined_at_whitespace() -> None:
    # PaddleOCR splits a line into tokens and also splits punctuation off a word: "ATT." comes
    # back as "ATT" + ". ". Tokens are joined until whitespace; the word's polygon runs from the
    # first token's left edge to the last token's right edge.
    text_word = [
        ["ATT", ". ", "GEN", " ", "Fax", ":", "614"],
        ["Dec", " '", "98"],
        [" "],
    ]
    regions = [
        [
            _box(0, 30),
            _box(30, 35),
            _box(40, 70),
            _box(70, 75),
            _box(80, 100),
            _box(100, 104),
            _box(110, 140),
        ],
        [_box(0, 30, 50, 60), _box(32, 36, 50, 60), _box(36, 50, 50, 60)],
        [_box(0, 5)],
    ]
    words = words_from_word_tokens(text_word, regions, [0.9, 0.8, 0.1], width=200, height=100)
    assert [w.text for w in words] == ["ATT.", "GEN", "Fax:614", "Dec", "'98"]
    assert words[0].polygon == ((0.0, 0.1), (0.175, 0.1), (0.175, 0.2), (0.0, 0.2))
    assert words[2].polygon == ((0.4, 0.1), (0.7, 0.1), (0.7, 0.2), (0.4, 0.2))
    assert words[4].polygon == ((0.16, 0.5), (0.25, 0.5), (0.25, 0.6), (0.16, 0.6))
    # PaddleOCR scores lines, not words: every word gets its line's score.
    assert [w.confidence for w in words] == [0.9, 0.9, 0.9, 0.8, 0.8]


def test_paddleocr_rotated_token_corners_are_kept() -> None:
    # A tilted line: the joined polygon keeps the tilt (first token's left corners, last
    # token's right corners), so it is not flattened to a straight box.
    t1 = ((0.0, 0.0), (10.0, 1.0), (9.0, 11.0), (-1.0, 10.0))
    t2 = ((10.0, 1.0), (20.0, 2.0), (19.0, 12.0), (9.0, 11.0))
    words = words_from_word_tokens([["ab", "c"]], [[t1, t2]], [0.5], width=100, height=100)
    assert words[0].text == "abc"
    assert words[0].polygon == ((0.0, 0.0), (0.2, 0.02), (0.19, 0.12), (-0.01, 0.1))


def test_paddleocr_upright_token_boxes_follow_a_tilted_line() -> None:
    # PaddleOCR cuts the line's axis-aligned span, so token boxes are upright even when the
    # line polygon (rec_polys) is tilted. With the polygon they are re-seated along it.
    line = ((0.0, 0.0), (100.0, 10.0), (100.0, 30.0), (0.0, 20.0))  # top edge rises 10 per 100
    upright = [_box(0, 40, 0, 30), _box(60, 100, 0, 30)]
    words = words_from_word_tokens(
        [["ab", "cd"]], [[*upright]], [0.5], width=1, height=1, line_polys=[line]
    )
    assert words[0].text == "abcd"
    assert words[0].polygon == ((0.0, 0.0), (100.0, 10.0), (100.0, 30.0), (0.0, 20.0))
    words = words_from_word_tokens(
        [["ab", " cd"]], [[*upright]], [0.5], width=1, height=1, line_polys=[line]
    )
    assert [w.polygon for w in words] == [
        ((0.0, 0.0), (40.0, 4.0), (40.0, 24.0), (0.0, 20.0)),
        ((60.0, 6.0), (100.0, 10.0), (100.0, 30.0), (60.0, 26.0)),
    ]


def test_paddleocr_mismatched_tokens_are_an_error() -> None:
    with pytest.raises(ValueError, match="tokens"):
        words_from_word_tokens([["a", "b"]], [[_box(0, 1)]], [0.5], width=10, height=10)
    with pytest.raises(ValueError, match="lines"):
        words_from_word_tokens([["a"]], [[_box(0, 1)]], [], width=10, height=10)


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
    assert ENGINES["easyocr"].missing() == "pip install 'quadscore[easyocr]'"
    assert ENGINES["paddleocr"].missing() == "pip install 'quadscore[paddleocr]'"


def test_unknown_engine() -> None:
    with pytest.raises(ValueError, match="unknown engine"):
        get_engine("nope")


@pytest.mark.parametrize(
    ("engine", "module"),
    [
        ("doctr", "doctr.models"),
        ("doctr-poly", "doctr.models"),
        ("rapidocr", "rapidocr"),
        ("easyocr", "easyocr"),
        ("paddleocr", "paddleocr"),
    ],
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
