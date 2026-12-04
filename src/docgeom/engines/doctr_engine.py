"""docTR adapter. Needs ``pip install 'docgeom-eval[doctr]'``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

from docgeom.engines.base import EngineUnavailable, package_version
from docgeom.geometry import box_to_quad
from docgeom.types import EngineInfo, Quad, Word

DET_ARCH = "fast_base"
RECO_ARCH = "crnn_vgg16_bn"


def geometry_to_quad(geometry: Sequence[Sequence[float]]) -> Quad:
    """docTR geometry is relative: ((xmin, ymin), (xmax, ymax)) or four (x, y) corners."""
    if len(geometry) == 2:
        (x0, y0), (x1, y1) = geometry
        return box_to_quad(float(x0), float(y0), float(x1), float(y1))
    if len(geometry) == 4:
        p0, p1, p2, p3 = ((float(x), float(y)) for x, y in geometry)
        return (p0, p1, p2, p3)
    raise ValueError(f"unexpected docTR geometry with {len(geometry)} points")


def words_from_export(page: dict[str, Any]) -> list[Word]:
    """Flatten one exported docTR page (blocks -> lines -> words) in docTR's order."""
    return [
        Word(word["value"], geometry_to_quad(word["geometry"]), float(word["confidence"]))
        for block in page["blocks"]
        for line in block["lines"]
        for word in line["words"]
    ]


class DoctrEngine:
    def __init__(self, assume_straight_pages: bool = True) -> None:
        try:
            from doctr.models import ocr_predictor
        except ImportError as e:
            raise EngineUnavailable(
                "docTR is not installed: pip install 'docgeom-eval[doctr]'"
            ) from e
        self._predictor = ocr_predictor(
            det_arch=DET_ARCH,
            reco_arch=RECO_ARCH,
            pretrained=True,
            assume_straight_pages=assume_straight_pages,
        )
        self.info = EngineInfo(
            name="doctr" if assume_straight_pages else "doctr-poly",
            version=package_version("python-doctr"),
            options={
                "det_arch": DET_ARCH,
                "reco_arch": RECO_ARCH,
                "assume_straight_pages": str(assume_straight_pages),
            },
        )

    def recognize(self, image: Image.Image) -> list[Word]:
        doc = self._predictor([np.asarray(image.convert("RGB"))])
        return words_from_export(doc.export()["pages"][0])
