"""Hand-worked cases for polygon geometry."""

from __future__ import annotations

import pytest

from quadscore.geometry import box_to_quad, iou_matrix, polygon_iou, to_relative
from quadscore.types import Quad


def sq(x0: float, y0: float, x1: float, y1: float) -> Quad:
    return box_to_quad(x0, y0, x1, y1)


def test_box_to_quad_is_clockwise_from_top_left() -> None:
    assert box_to_quad(1, 2, 3, 4) == ((1, 2), (3, 2), (3, 4), (1, 4))


def test_box_to_quad_rejects_inverted_box() -> None:
    with pytest.raises(ValueError, match="xmin"):
        box_to_quad(3, 2, 1, 4)


def test_to_relative_divides_by_page_size() -> None:
    assert to_relative(sq(10, 20, 30, 40), 100, 200) == (
        (0.1, 0.1),
        (0.3, 0.1),
        (0.3, 0.2),
        (0.1, 0.2),
    )


def test_identical_squares_iou_is_one() -> None:
    assert polygon_iou(sq(0, 0, 2, 2), sq(0, 0, 2, 2)) == pytest.approx(1.0)


def test_overlapping_squares_iou_one_seventh() -> None:
    # intersection [1,2]x[1,2] = 1, union = 4 + 4 - 1 = 7
    assert polygon_iou(sq(0, 0, 2, 2), sq(1, 1, 3, 3)) == pytest.approx(1 / 7)


def test_disjoint_iou_is_zero() -> None:
    assert polygon_iou(sq(0, 0, 1, 1), sq(5, 5, 6, 6)) == 0.0


def test_touching_edges_iou_is_zero() -> None:
    assert polygon_iou(sq(0, 0, 1, 1), sq(1, 0, 2, 1)) == 0.0


def test_diamond_inside_square_iou_half() -> None:
    # square [-1,1]^2 has area 4; the diamond (|x|+|y|<=1) has area 2 and lies inside it.
    diamond: Quad = ((0, -1), (1, 0), (0, 1), (-1, 0))
    assert polygon_iou(sq(-1, -1, 1, 1), diamond) == pytest.approx(0.5)


def test_point_order_does_not_matter() -> None:
    # self-intersecting "bow-tie" order of the same four corners
    bowtie: Quad = ((0, 0), (2, 2), (2, 0), (0, 2))
    assert polygon_iou(sq(0, 0, 2, 2), bowtie) == pytest.approx(1.0)


def test_zero_area_polygon_iou_is_zero() -> None:
    line: Quad = ((0, 0), (1, 0), (1, 0), (0, 0))
    assert polygon_iou(line, line) == 0.0


def test_iou_is_invariant_to_page_scaling() -> None:
    a, b = sq(10, 10, 50, 30), sq(20, 15, 60, 35)
    assert polygon_iou(to_relative(a, 400, 100), to_relative(b, 400, 100)) == pytest.approx(
        polygon_iou(a, b)
    )


def test_iou_matrix_shape_and_values() -> None:
    gts = [sq(0, 0, 2, 2), sq(10, 0, 12, 2)]
    preds = [sq(1, 1, 3, 3), sq(10, 0, 12, 2), sq(50, 50, 51, 51)]
    m = iou_matrix(gts, preds)
    assert m.shape == (2, 3)
    assert m[0, 0] == pytest.approx(1 / 7)
    assert m[1, 1] == pytest.approx(1.0)
    assert m[0, 2] == 0.0


def test_iou_matrix_handles_empty_sides() -> None:
    assert iou_matrix([], [sq(0, 0, 1, 1)]).shape == (0, 1)
    assert iou_matrix([sq(0, 0, 1, 1)], []).shape == (1, 0)
