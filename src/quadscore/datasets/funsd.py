"""FUNSD (Jaume et al., ICDAR-OST 2019): 199 scanned forms with word-level boxes.

Terms of use (https://guillaumejaume.github.io/FUNSD/work/): non-commercial, research and
educational purposes only. The archive is fetched on demand from the authors' site and is never
redistributed by this project.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from PIL import Image

from quadscore.geometry import box_to_quad, to_relative
from quadscore.types import Page, Word

URL = "https://guillaumejaume.github.io/FUNSD/dataset.zip"
SHA256 = "c31735649e4f441bcbb4fd0f379574f7520b42286e80b01d80b445649d54761f"
TERMS = (
    "FUNSD terms of use: non-commercial, research and educational purposes only "
    "(https://guillaumejaume.github.io/FUNSD/work/)."
)
SPLITS = {"train": "training_data", "test": "testing_data"}


def cache_root() -> Path:
    return Path(os.environ.get("QUADSCORE_CACHE", Path.home() / ".cache" / "quadscore"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract(archive: Path, dest: Path) -> None:
    """Extract only ``dataset/...`` members and refuse paths that escape ``dest``."""
    root = dest.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            name = member.filename
            if not name.startswith("dataset/") or name.endswith(".DS_Store"):
                continue
            target = (dest / name).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"unsafe path in archive: {name}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)


def ensure_funsd(cache_dir: Path | None = None, url: str = URL, sha256: str = SHA256) -> Path:
    """Download (once), verify and extract FUNSD. Returns the extracted ``dataset`` directory."""
    base = (cache_dir or cache_root()) / "funsd"
    root = base / "dataset"
    if root.is_dir():  # only ever created by the atomic rename below
        return root
    base.mkdir(parents=True, exist_ok=True)
    archive = base / "dataset.zip"
    if not archive.exists():
        print(f"Downloading FUNSD (~17 MB) from {url}\n{TERMS}", file=sys.stderr)
        partial = archive.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as resp, partial.open("wb") as out:
            shutil.copyfileobj(resp, out)
        partial.rename(archive)
    digest = _sha256(archive)
    if digest != sha256:
        archive.unlink()
        raise ValueError(f"FUNSD checksum mismatch: got {digest}, expected {sha256}")
    staging = base / "staging"
    shutil.rmtree(staging, ignore_errors=True)
    _safe_extract(archive, staging)
    (staging / "dataset").rename(root)
    staging.rmdir()
    return root


def parse_annotation(data: dict[str, Any], width: int, height: int) -> list[Word]:
    """Words in annotation order; each FUNSD entity is one reading-order group.

    FUNSD orders words inside an entity but not the entities on the page, so reading order is
    only scored within an entity. Words with empty text are dropped.
    """
    words = []
    for entity in data["form"]:
        for word in entity["words"]:
            text = word["text"].strip()
            if not text:
                continue
            x0, y0, x1, y1 = word["box"]
            quad = to_relative(box_to_quad(x0, y0, x1, y1), width, height)
            words.append(Word(text, quad, group=int(entity["id"])))
    return words


def load_funsd(
    split: str = "test", limit: int | None = None, cache_dir: Path | None = None
) -> Iterator[Page]:
    if split not in SPLITS:
        raise ValueError(f"FUNSD split must be one of {sorted(SPLITS)}, got {split!r}")
    folder = ensure_funsd(cache_dir) / SPLITS[split]
    annotations = sorted((folder / "annotations").glob("*.json"))
    for path in annotations[:limit]:
        with Image.open(folder / "images" / f"{path.stem}.png") as im:
            image = im.convert("RGB")
        data = json.loads(path.read_text(encoding="utf-8"))
        yield Page(path.stem, image, parse_annotation(data, image.width, image.height))
