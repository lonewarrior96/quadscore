"""EasyOCR adapter. Needs ``pip install 'quadscore[easyocr]'``."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from PIL import Image

from quadscore.engines.base import EngineUnavailable, package_version
from quadscore.geometry import to_relative
from quadscore.types import EngineInfo, Quad, Word

#: EasyOCR merges neighbouring word boxes into one line box when the gap between them is below
#: ``width_ths`` x box height (default 0.5). 0.0 turns that merging off, so boxes stay at word
#: level, which is what the datasets here score.
WIDTH_THS = 0.0

ReadtextResult = tuple[Sequence[Sequence[float]], str, float]


def words_from_readtext(results: Iterable[ReadtextResult], width: int, height: int) -> list[Word]:
    """Convert ``Reader.readtext`` output (pixel corners, text, confidence), in EasyOCR's order."""
    words = []
    for box, text, score in results:
        if not text.strip():
            continue
        p0, p1, p2, p3 = ((float(x), float(y)) for x, y in box)
        quad: Quad = (p0, p1, p2, p3)
        words.append(Word(text, to_relative(quad, width, height), float(score)))
    return words


class EasyOcrEngine:
    def __init__(self, langs: Sequence[str] = ("en",), width_ths: float = WIDTH_THS) -> None:
        try:
            import easyocr
        except ImportError as e:
            raise EngineUnavailable(
                "EasyOCR is not installed: pip install 'quadscore[easyocr]'"
            ) from e
        self._reader = easyocr.Reader(list(langs), gpu=False, verbose=False)
        self._width_ths = width_ths
        self.info = EngineInfo(
            name="easyocr",
            version=package_version("easyocr"),
            options={"langs": ",".join(langs), "width_ths": f"{width_ths:g}", "gpu": "False"},
        )

    def recognize(self, image: Image.Image) -> list[Word]:
        rgb = image.convert("RGB")
        results: Any = self._reader.readtext(np.asarray(rgb), width_ths=self._width_ths)
        return words_from_readtext(results, rgb.width, rgb.height)
