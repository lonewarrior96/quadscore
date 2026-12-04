"""RapidOCR adapter. Needs ``pip install 'docgeom-eval[rapidocr]'``."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from PIL import Image

from docgeom.engines.base import EngineUnavailable, package_version
from docgeom.geometry import to_relative
from docgeom.types import EngineInfo, Quad, Word

WordResult = tuple[str, float, Sequence[Sequence[float]] | None]


def words_from_word_results(
    word_results: Iterable[Iterable[WordResult]], width: int, height: int
) -> list[Word]:
    """Flatten RapidOCR ``word_results`` (one tuple of words per line, pixel corners)."""
    words = []
    for line in word_results:
        for text, score, box in line:
            if box is None or not text.strip():
                continue
            p0, p1, p2, p3 = ((float(x), float(y)) for x, y in box)
            quad: Quad = (p0, p1, p2, p3)
            words.append(Word(text, to_relative(quad, width, height), float(score)))
    return words


class RapidOcrEngine:
    def __init__(self) -> None:
        try:
            from rapidocr import RapidOCR
        except ImportError as e:
            raise EngineUnavailable(
                "RapidOCR is not installed: pip install 'docgeom-eval[rapidocr]'"
            ) from e
        self._engine = RapidOCR()
        self.info = EngineInfo(
            name="rapidocr",
            version=package_version("rapidocr"),
            options={"return_word_box": "True", "models": "package defaults (PP-OCR ONNX)"},
        )

    def recognize(self, image: Image.Image) -> list[Word]:
        rgb = image.convert("RGB")
        # RapidOCR's return type is a union over pipeline stages; the full pipeline (det + rec)
        # returns RapidOCROutput, which has ``txts`` and ``word_results``.
        out: Any = self._engine(np.asarray(rgb), return_word_box=True)
        if not out.txts:
            return []
        if out.word_results is None:
            raise RuntimeError("this RapidOCR version returned no word boxes (return_word_box)")
        return words_from_word_results(out.word_results, rgb.width, rgb.height)
