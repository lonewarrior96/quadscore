"""The perturbed image and the transformed ground truth must stay aligned."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from quadscore.geometry import box_to_quad, to_relative
from quadscore.transforms import Perturbation, affine_for, perturb_page, transform_points
from quadscore.types import Page, Word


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


@pytest.mark.parametrize(
    "p", [Perturbation("rotate", 7), Perturbation("rotate", -3), Perturbation("shear", -4)]
)
def test_ground_truth_polygons_stay_on_their_ink(p: Perturbation) -> None:
    # Three 6x6 ink blocks far apart (near corners and the centre). After the perturbation, the
    # darkness-weighted centroid of each block's pixels must sit on the centre of its transformed
    # ground-truth polygon. Pixels go through Pillow; polygons go through our matrix.
    width, height = 300, 200
    img = Image.new("L", (width, height), 255)
    words = []
    for x0, y0 in [(10, 10), (147, 97), (280, 180)]:
        ImageDraw.Draw(img).rectangle((x0, y0, x0 + 5, y0 + 5), fill=0)  # covers [x0, x0+6)
        words.append(Word("x", to_relative(box_to_quad(x0, y0, x0 + 6, y0 + 6), width, height)))
    out = perturb_page(Page("p", img.convert("RGB"), words), p)
    dark = 255.0 - np.asarray(out.image.convert("L"), dtype=float)
    ow, oh = out.image.size
    for word in out.words:
        cx = float(np.mean([x for x, _ in word.polygon])) * ow
        cy = float(np.mean([y for _, y in word.polygon])) * oh
        x_lo, y_lo = int(cx) - 8, int(cy) - 8
        win = dark[y_lo : int(cy) + 9, x_lo : int(cx) + 9]
        ys, xs = np.mgrid[y_lo : y_lo + win.shape[0], x_lo : x_lo + win.shape[1]]
        # +0.5: pixel (i, j) covers [j, j+1) x [i, i+1), so its centre is at (j+0.5, i+0.5)
        ink = (float((xs * win).sum() / win.sum()) + 0.5, float((ys * win).sum() / win.sum()) + 0.5)
        assert ink == pytest.approx((cx, cy), abs=0.25)


def test_perturb_page_keeps_text_group_and_id() -> None:
    page = Page(
        "p1", Image.new("RGB", (50, 40), "white"), [Word("hi", box_to_quad(0, 0, 1, 1), group=3)]
    )
    out = perturb_page(page, Perturbation("rotate", 3))
    assert out.id == "p1"
    assert (out.words[0].text, out.words[0].group) == ("hi", 3)
    assert out.image.size != page.image.size


@pytest.mark.parametrize("spec", ["shear+46", "shear-89.9", "rotate+91", "rotate-180"])
def test_angles_are_bounded(spec: str) -> None:
    with pytest.raises(ValueError, match="within"):
        Perturbation.parse(spec)
