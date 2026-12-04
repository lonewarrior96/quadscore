"""The perturbed image and the transformed ground truth must stay aligned."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from docgeom.geometry import box_to_quad, to_relative
from docgeom.transforms import Perturbation, affine_for, perturb_page, transform_points
from docgeom.types import Page, Word


def test_parse_and_name_round_trip() -> None:
    p = Perturbation.parse("rotate-3")
    assert p == Perturbation("rotate", -3.0)
    assert p.name == "rotate-3"
    assert Perturbation.parse("shear+2.5").name == "shear+2.5"
    assert Perturbation.parse("rotate5") == Perturbation("rotate", 5.0)


@pytest.mark.parametrize("bad", ["spin+3", "rotate", "rotate+x", ""])
def test_parse_rejects_bad_spec(bad: str) -> None:
    with pytest.raises(ValueError, match="perturbation"):
        Perturbation.parse(bad)


def test_rotate_90_maps_corners_and_swaps_size() -> None:
    # 90 degrees counter-clockwise: the top-right corner becomes the top-left corner,
    # the top-left corner becomes the bottom-left corner, and a 200x100 page becomes 100x200.
    m, (w, h) = affine_for(Perturbation("rotate", 90), 200, 100)
    assert (w, h) == (100, 200)
    out = transform_points(m, [(200, 0), (0, 0)])
    assert out[0] == pytest.approx((0, 0), abs=1e-9)
    assert out[1] == pytest.approx((0, 200), abs=1e-9)


def test_shear_keeps_height_and_widens_page() -> None:
    m, (w, h) = affine_for(Perturbation("shear", 45), 100, 100)
    # x' = x + tan(45) * y: the page becomes a parallelogram 200 wide, 100 high
    assert (w, h) == (200, 100)
    top, bottom = transform_points(m, [(0, 0), (0, 100)])
    assert top == pytest.approx((0, 0))
    assert bottom == pytest.approx((100, 100))


def test_zero_rotation_is_identity() -> None:
    m, size = affine_for(Perturbation("rotate", 0), 120, 80)
    assert size == (120, 80)
    assert transform_points(m, [(13.5, 7.25)])[0] == pytest.approx((13.5, 7.25))


@pytest.mark.parametrize("p", [Perturbation("rotate", 7), Perturbation("shear", -4)])
def test_pixels_follow_the_matrix(p: Perturbation) -> None:
    img = Image.new("L", (300, 200), 255)
    ImageDraw.Draw(img).rectangle((60, 50, 65, 55), fill=0)  # 6x6 block, centre (63, 53)
    m, _ = affine_for(p, 300, 200)
    word = Word("x", to_relative(box_to_quad(60, 50, 66, 56), 300, 200))
    out = perturb_page(Page("p", img.convert("RGB"), [word]), p)
    arr = np.asarray(out.image.convert("L"))
    ys, xs = np.nonzero(arr < 128)
    expected = transform_points(m, [(63, 53)])[0]
    assert (xs.mean() + 0.5, ys.mean() + 0.5) == pytest.approx(expected, abs=1.0)
    # the transformed ground-truth polygon is centred on the same spot
    cx = np.mean([x for x, _ in out.words[0].polygon]) * out.image.width
    cy = np.mean([y for _, y in out.words[0].polygon]) * out.image.height
    assert (cx, cy) == pytest.approx(expected, abs=1e-6)


def test_perturb_page_keeps_text_group_and_id() -> None:
    page = Page(
        "p1", Image.new("RGB", (50, 40), "white"), [Word("hi", box_to_quad(0, 0, 1, 1), group=3)]
    )
    out = perturb_page(page, Perturbation("rotate", 3))
    assert out.id == "p1"
    assert (out.words[0].text, out.words[0].group) == ("hi", 3)
    assert out.image.size != page.image.size
