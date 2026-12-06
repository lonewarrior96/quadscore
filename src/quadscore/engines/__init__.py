"""Engine registry. Each adapter imports its engine lazily, so a missing engine is a clear error
only when it is asked for."""

from __future__ import annotations

import importlib.util
import shutil
from collections.abc import Callable
from dataclasses import dataclass

from quadscore.engines.base import Engine, EngineUnavailable


def _doctr() -> Engine:
    from quadscore.engines.doctr_engine import DoctrEngine

    return DoctrEngine(assume_straight_pages=True)


def _doctr_poly() -> Engine:
    from quadscore.engines.doctr_engine import DoctrEngine

    return DoctrEngine(assume_straight_pages=False)


def _rapidocr() -> Engine:
    from quadscore.engines.rapidocr_engine import RapidOcrEngine

    return RapidOcrEngine()


def _tesseract() -> Engine:
    from quadscore.engines.tesseract_engine import TesseractEngine

    return TesseractEngine()


def _easyocr() -> Engine:
    from quadscore.engines.easyocr_engine import EasyOcrEngine

    return EasyOcrEngine()


def _paddleocr() -> Engine:
    from quadscore.engines.paddleocr_engine import PaddleOcrEngine

    return PaddleOcrEngine()


def _module_hint(module: str, extra: str) -> Callable[[], str | None]:
    def check() -> str | None:
        if importlib.util.find_spec(module) is None:
            return f"pip install 'quadscore[{extra}]'"
        return None

    return check


def _tesseract_hint() -> str | None:
    return None if shutil.which("tesseract") else "install the tesseract binary"


@dataclass(frozen=True)
class EngineSpec:
    factory: Callable[[], Engine]
    description: str
    #: Cheap check (no model loading): ``None`` if installed, else an install hint.
    missing: Callable[[], str | None]


ENGINES: dict[str, EngineSpec] = {
    "doctr": EngineSpec(
        _doctr, "docTR, straight boxes (assume_straight_pages=True)", _module_hint("doctr", "doctr")
    ),
    "doctr-poly": EngineSpec(
        _doctr_poly,
        "docTR, 4-point polygons (assume_straight_pages=False)",
        _module_hint("doctr", "doctr"),
    ),
    "rapidocr": EngineSpec(
        _rapidocr,
        "RapidOCR (PP-OCR ONNX models), word boxes split from line boxes",
        _module_hint("rapidocr", "rapidocr"),
    ),
    "tesseract": EngineSpec(_tesseract, "Tesseract CLI, word boxes (straight)", _tesseract_hint),
    "easyocr": EngineSpec(
        _easyocr,
        "EasyOCR (CRAFT + CRNN), word boxes (width_ths=0, no line merging)",
        _module_hint("easyocr", "easyocr"),
    ),
    "paddleocr": EngineSpec(
        _paddleocr,
        "PaddleOCR 3.x pipeline, word boxes from return_word_box",
        _module_hint("paddleocr", "paddleocr"),
    ),
}


def get_engine(name: str) -> Engine:
    if name not in ENGINES:
        raise ValueError(f"unknown engine {name!r}; choose from {sorted(ENGINES)}")
    return ENGINES[name].factory()


__all__ = ["ENGINES", "Engine", "EngineSpec", "EngineUnavailable", "get_engine"]
