"""Dataset registry. Every dataset yields :class:`quadscore.types.Page` objects."""

from __future__ import annotations

from collections.abc import Iterator

from quadscore.datasets.funsd import TERMS as FUNSD_TERMS
from quadscore.datasets.funsd import load_funsd
from quadscore.datasets.synthetic import synthetic_pages
from quadscore.types import Page

DATASETS: dict[str, str] = {
    "funsd": "FUNSD forms, word boxes. " + FUNSD_TERMS,
    "synthetic": "Generated pages (Pillow's bundled font), no download. Apache-2.0.",
}


def load_dataset(name: str, split: str = "test", limit: int | None = None) -> Iterator[Page]:
    if name == "funsd":
        return load_funsd(split=split, limit=limit)
    if name == "synthetic":
        return iter(synthetic_pages(n=limit or 3))
    raise ValueError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
