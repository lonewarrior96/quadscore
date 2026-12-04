"""Polygon helpers. IoU is computed on the convex hull of each 4-point polygon."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import shapely
from numpy.typing import NDArray

from quadscore.types import Quad


def box_to_quad(xmin: float, ymin: float, xmax: float, ymax: float) -> Quad:
    """Axis-aligned box -> 4 corners, clockwise from top-left."""
    if xmin > xmax or ymin > ymax:
        raise ValueError(f"need xmin <= xmax and ymin <= ymax, got {(xmin, ymin, xmax, ymax)}")
    return ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax))


def to_relative(quad: Quad, width: float, height: float) -> Quad:
    """Absolute pixel corners -> corners relative to the page size."""
    p0, p1, p2, p3 = ((x / width, y / height) for x, y in quad)
    return (p0, p1, p2, p3)


def _hulls(quads: Sequence[Quad]) -> NDArray[np.object_]:
    if not quads:
        return np.empty(0, dtype=object)
    coords = np.asarray(quads, dtype=float)
    # Convex hull makes the result independent of corner order (engines differ on it).
    hulls: NDArray[np.object_] = shapely.convex_hull(shapely.multipoints(coords))
    return hulls


def iou_matrix(gts: Sequence[Quad], preds: Sequence[Quad]) -> NDArray[np.float64]:
    """IoU of every ground-truth polygon (rows) with every predicted polygon (columns).

    IoU is the same in relative and pixel coordinates: scaling x and y by constants multiplies
    every area by the same factor.
    """
    out = np.zeros((len(gts), len(preds)), dtype=float)
    if not gts or not preds:
        return out
    a, b = _hulls(gts), _hulls(preds)
    area_a, area_b = shapely.area(a), shapely.area(b)
    # Only compute exact intersections for pairs whose bounding boxes overlap.
    ba, bb = shapely.bounds(a), shapely.bounds(b)
    overlap = (
        (ba[:, None, 0] < bb[None, :, 2])
        & (bb[None, :, 0] < ba[:, None, 2])
        & (ba[:, None, 1] < bb[None, :, 3])
        & (bb[None, :, 1] < ba[:, None, 3])
    )
    rows, cols = np.nonzero(overlap)
    if rows.size:
        inter = shapely.area(shapely.intersection(a[rows], b[cols]))
        union = area_a[rows] + area_b[cols] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            out[rows, cols] = np.where(union > 0, inter / union, 0.0)
    return out


def polygon_iou(a: Quad, b: Quad) -> float:
    return float(iou_matrix([a], [b])[0, 0])
