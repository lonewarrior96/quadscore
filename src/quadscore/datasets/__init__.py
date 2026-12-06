"""Dataset registry. Every dataset yields :class:`quadscore.types.Page` objects.

Loaders are imported when a dataset is loaded, so listing datasets stays cheap.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from quadscore.types import Page

FUNSD_TERMS = (
    "FUNSD terms of use: non-commercial, research and educational purposes only "
    "(https://guillaumejaume.github.io/FUNSD/work/)."
)

DATASETS: dict[str, str] = {
    "funsd": "FUNSD forms, word boxes. " + FUNSD_TERMS,
    "synthetic": "Generated pages (Pillow's bundled font), no download. Apache-2.0.",
}

#: Splits each dataset accepts; the first one is the default.
SPLITS: dict[str, tuple[str, ...]] = {"funsd": ("test", "train"), "synthetic": ("test",)}


def load_dataset(name: str, split: str = "test", limit: int | None = None) -> Iterator[Page]:
    if name == "funsd":
        from quadscore.datasets.funsd import load_funsd

        return load_funsd(split=split, limit=limit)
    if name == "synthetic":
        from quadscore.datasets.synthetic import synthetic_pages

        return iter(synthetic_pages(n=limit or 3))
    raise ValueError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
