from __future__ import annotations

import hashlib

from PIL import Image

from quadscore.types import EngineInfo, Page, Word


def image_key(image: Image.Image) -> str:
    return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


class OracleEngine:
    """Returns the ground truth of pages it was given, looked up by exact image bytes.

    ``drop_every`` removes every n-th word, and ``reverse`` reverses the output order, so tests can
    produce known recall and reading-order numbers without a real OCR engine.
    """

    def __init__(self, pages: list[Page], drop_every: int = 0, reverse: bool = False) -> None:
        self._truth = {image_key(p.image): p.words for p in pages}
        self._drop = drop_every
        self._reverse = reverse
        self.info = EngineInfo("oracle", "0", {"drop_every": str(drop_every)})

    def recognize(self, image: Image.Image) -> list[Word]:
        words = list(self._truth.get(image_key(image), []))
        if self._drop:
            words = [w for i, w in enumerate(words) if (i + 1) % self._drop]
        return words[::-1] if self._reverse else words
