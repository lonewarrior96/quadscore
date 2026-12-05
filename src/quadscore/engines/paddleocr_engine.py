"""PaddleOCR (3.x) adapter. Needs ``pip install 'quadscore[paddleocr]'``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

from quadscore.engines.base import EngineUnavailable, package_version
from quadscore.geometry import to_relative
from quadscore.types import EngineInfo, Quad, Word

TokenQuad = Sequence[Sequence[float]]


def _join(quads: list[TokenQuad]) -> Quad:
    """Left corners of the first token, right corners of the last (keeps a tilted line tilted)."""
    first, last = quads[0], quads[-1]
    p0, p1, p2, p3 = ((float(x), float(y)) for x, y in (first[0], last[1], last[2], first[3]))
    return (p0, p1, p2, p3)


def _group_tokens(
    tokens: Sequence[str], quads: Sequence[TokenQuad]
) -> list[tuple[str, list[TokenQuad]]]:
    """Join tokens into (word, token boxes) until a token is, starts or ends with whitespace."""
    groups: list[tuple[str, list[TokenQuad]]] = []
    text, parts = "", list[TokenQuad]()
    for token, quad in zip(tokens, quads, strict=True):
        if token[:1].isspace() and text:
            groups.append((text, parts))
            text, parts = "", []
        if token.strip():
            text += token.strip()
            parts.append(quad)
        if token[-1:].isspace() and text:
            groups.append((text, parts))
            text, parts = "", []
    if text:
        groups.append((text, parts))
    return groups


def words_from_word_tokens(
    text_word: Sequence[Sequence[str]],
    text_word_region: Sequence[Sequence[TokenQuad]],
    rec_scores: Sequence[float],
    width: int,
    height: int,
) -> list[Word]:
    """Turn PaddleOCR's per-line tokens (``return_word_box=True``) into whitespace words.

    PaddleOCR splits punctuation off words ("ATT." -> "ATT", ". "), so tokens are joined until
    one is, starts or ends with whitespace. A word gets its line's recognition score, because
    PaddleOCR scores lines, not words.
    """
    if not len(text_word) == len(text_word_region) == len(rec_scores):
        raise ValueError(
            f"PaddleOCR output has {len(text_word)} token lines, "
            f"{len(text_word_region)} region lines and {len(rec_scores)} scores"
        )
    words: list[Word] = []
    for tokens, quads, score in zip(text_word, text_word_region, rec_scores, strict=True):
        if len(tokens) != len(quads):
            raise ValueError(f"{len(tokens)} tokens but {len(quads)} token boxes in one line")
        for text, parts in _group_tokens(tokens, quads):
            words.append(Word(text, to_relative(_join(parts), width, height), float(score)))
    return words


class PaddleOcrEngine:
    def __init__(self) -> None:
        try:
            from paddleocr import PaddleOCR
        except ImportError as e:
            raise EngineUnavailable(
                "PaddleOCR is not installed: pip install 'quadscore[paddleocr]'"
            ) from e
        # Document unwarping and whole-page orientation correction return coordinates in the
        # corrected image, not the input image, so they are turned off. Everything else is the
        # package default (models included).
        options = {
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "return_word_box": True,
            "device": "cpu",
        }
        self._ocr = PaddleOCR(**options)
        self.info = EngineInfo(
            name="paddleocr",
            version=package_version("paddleocr"),
            options={k: str(v) for k, v in options.items()},
        )

    def recognize(self, image: Image.Image) -> list[Word]:
        rgb = image.convert("RGB")
        results: Any = self._ocr.predict(np.asarray(rgb))
        res = results[0]
        if not res["rec_texts"]:
            return []
        return words_from_word_tokens(
            res["text_word"], res["text_word_region"], res["rec_scores"], rgb.width, rgb.height
        )
