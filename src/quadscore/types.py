"""The one geometry format every engine and dataset is converted to."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

Point = tuple[float, float]
#: Four corners, clockwise from top-left for axis-aligned boxes. Coordinates are relative to the
#: page (x / width, y / height), so (0, 0) is the top-left and (1, 1) the bottom-right corner.
Quad = tuple[Point, Point, Point, Point]


@dataclass(frozen=True)
class Word:
    """A word: text plus a 4-point polygon in relative page coordinates.

    ``confidence`` is the engine's score in [0, 1] (``None`` for ground truth or when the engine
    gives none). ``group`` is only meaningful for ground truth: reading order is compared only
    between words of the same group (for example one FUNSD entity), because a dataset may not
    define an order between groups.
    """

    text: str
    polygon: Quad
    confidence: float | None = None
    group: int = 0


@dataclass(frozen=True)
class EngineInfo:
    name: str
    version: str
    options: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Page:
    """One ground-truth page: an image and its words in reading order."""

    id: str
    image: Image.Image
    words: list[Word]
