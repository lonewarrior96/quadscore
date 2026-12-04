"""Tesseract adapter: calls the ``tesseract`` binary (no Python wrapper needed)."""

from __future__ import annotations

import csv
import io
import shutil
import subprocess

from PIL import Image

from quadscore.engines.base import EngineUnavailable
from quadscore.geometry import box_to_quad, to_relative
from quadscore.types import EngineInfo, Word

WORD_LEVEL = "5"


def parse_tsv(tsv: str, width: int, height: int) -> list[Word]:
    """Word rows (level 5) of ``tesseract ... tsv`` output, in Tesseract's order."""
    words = []
    reader = csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)
    for row in reader:
        text = (row.get("text") or "").strip()
        if row["level"] != WORD_LEVEL or not text or float(row["conf"]) < 0:
            continue
        x, y, w, h = (int(row[k]) for k in ("left", "top", "width", "height"))
        quad = to_relative(box_to_quad(x, y, x + w, y + h), width, height)
        words.append(Word(text, quad, float(row["conf"]) / 100))
    return words


class TesseractEngine:
    def __init__(self, lang: str = "eng", psm: int = 3) -> None:
        binary = shutil.which("tesseract")
        if binary is None:
            raise EngineUnavailable(
                "the tesseract binary is not on PATH (macOS: brew install tesseract; "
                "Debian/Ubuntu: apt install tesseract-ocr)"
            )
        self._cmd = [binary, "stdin", "stdout", "-l", lang, "--psm", str(psm), "tsv"]
        version = subprocess.run(
            [binary, "--version"], capture_output=True, text=True, check=True
        ).stdout.split("\n", 1)[0]
        self.info = EngineInfo(
            name="tesseract",
            version=version.removeprefix("tesseract ").strip(),
            options={"lang": lang, "psm": str(psm)},
        )

    def recognize(self, image: Image.Image) -> list[Word]:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        proc = subprocess.run(
            self._cmd, input=buf.getvalue(), capture_output=True, check=True, timeout=300
        )
        return parse_tsv(proc.stdout.decode("utf-8"), image.width, image.height)
