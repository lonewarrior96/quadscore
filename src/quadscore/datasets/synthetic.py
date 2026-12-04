"""Tiny synthetic pages drawn with Pillow's bundled font: no download, exact ground truth."""

from __future__ import annotations

import random

from PIL import Image, ImageDraw, ImageFont

from quadscore.geometry import box_to_quad, to_relative
from quadscore.types import Page, Word

VOCAB = (
    "total",
    "amount",
    "date",
    "invoice",
    "number",
    "account",
    "balance",
    "page",
    "form",
    "name",
    "address",
    "city",
    "signed",
    "approved",
    "report",
    "summary",
    "item",
    "price",
    "quantity",
    "tax",
    "paid",
    "due",
    "reference",
    "office",
)


def synthetic_pages(n: int = 3, seed: int = 0, size: tuple[int, int] = (800, 600)) -> list[Page]:
    """Pages of black words on white, one reading-order group per page (rows, left to right)."""
    rng = random.Random(seed)
    font = ImageFont.load_default(size=28)
    width, height = size
    pages = []
    for k in range(n):
        image = Image.new("RGB", size, "white")
        draw = ImageDraw.Draw(image)
        words = []
        y: float = 40
        while y + 40 < height:
            x: float = 40
            while True:
                text = rng.choice(VOCAB)
                x0, y0, x1, y1 = draw.textbbox((x, y), text, font=font)
                if x1 + 40 > width:
                    break
                draw.text((x, y), text, fill="black", font=font)
                quad = box_to_quad(x0 - 2, y0 - 2, x1 + 2, y1 + 2)
                words.append(Word(text, to_relative(quad, width, height)))
                x = x1 + 24
            y += 56
        pages.append(Page(f"synthetic-{seed}-{k}", image, words))
    return pages
