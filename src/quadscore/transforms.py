"""Rotate or shear a page and its ground truth with the same affine matrix.

Coordinates are continuous pixel coordinates (the top-left corner of the image is (0, 0) and the
centre of the top-left pixel is (0.5, 0.5)), which is the convention Pillow's affine transform uses.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from quadscore.types import Page, Point, Quad, Word

Kind = Literal["rotate", "shear"]
#: Rotation is fine at any angle up to a quarter turn; shear grows the canvas by tan(angle).
MAX_DEGREES: dict[str, float] = {"rotate": 90.0, "shear": 45.0}
_SPEC = re.compile(r"^(rotate|shear)([+-]?\d+(?:\.\d+)?)$")


@dataclass(frozen=True)
class Perturbation:
    """``rotate``: counter-clockwise on screen by ``degrees``. ``shear``: x += tan(degrees) * y."""

    kind: Kind
    degrees: float

    def __post_init__(self) -> None:
        limit = MAX_DEGREES[self.kind]
        if not abs(self.degrees) <= limit:
            raise ValueError(f"{self.kind} angle must be within ±{limit:g} degrees")

    @property
    def name(self) -> str:
        return f"{self.kind}{self.degrees:+g}"

    @classmethod
    def parse(cls, spec: str) -> Perturbation:
        m = _SPEC.match(spec.strip())
        if not m:
            raise ValueError(f"bad perturbation {spec!r}; expected e.g. rotate+3 or shear-2")
        return cls(cast(Kind, m.group(1)), float(m.group(2)))

    def linear(self) -> NDArray[np.float64]:
        t = math.radians(self.degrees)
        if self.kind == "rotate":
            # y points down, so a counter-clockwise turn on screen is this matrix.
            c, s = math.cos(t), math.sin(t)
            return np.array([[c, s], [-s, c]])
        return np.array([[1.0, math.tan(t)], [0.0, 1.0]])


def affine_for(
    p: Perturbation, width: int, height: int
) -> tuple[NDArray[np.float64], tuple[int, int]]:
    """Forward 2x3 matrix (input pixel -> output pixel) and the output size.

    The output canvas is the bounding box of the transformed page, so nothing is cropped.
    """
    a = p.linear()
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=float)
    moved = corners @ a.T
    lo, hi = moved.min(axis=0), moved.max(axis=0)
    size = np.ceil(np.round(hi - lo, 9)).astype(int)
    return np.hstack([a, -lo[:, None]]), (int(size[0]), int(size[1]))


def transform_points(m: NDArray[np.float64], pts: Sequence[Point]) -> list[Point]:
    arr = np.asarray(pts, dtype=float) @ m[:, :2].T + m[:, 2]
    return [(float(x), float(y)) for x, y in arr]


def perturb_page(page: Page, p: Perturbation) -> Page:
    w, h = page.image.size
    m, (nw, nh) = affine_for(p, w, h)
    inv = np.linalg.inv(m[:, :2])
    inv_t = -inv @ m[:, 2]
    coeffs = (inv[0, 0], inv[0, 1], inv_t[0], inv[1, 0], inv[1, 1], inv_t[1])
    image = page.image.convert("RGB").transform(
        (nw, nh),
        Image.Transform.AFFINE,
        tuple(float(c) for c in coeffs),
        resample=Image.Resampling.BICUBIC,
        fillcolor=(255, 255, 255),
    )
    words = []
    for word in page.words:
        absolute = transform_points(m, [(x * w, y * h) for x, y in word.polygon])
        q0, q1, q2, q3 = ((x / nw, y / nh) for x, y in absolute)
        quad: Quad = (q0, q1, q2, q3)
        words.append(Word(word.text, quad, word.confidence, word.group))
    return Page(page.id, image, words)
