from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from quadscore.datasets import load_dataset
from quadscore.datasets.funsd import ensure_funsd, load_funsd, parse_annotation
from quadscore.datasets.synthetic import synthetic_pages


def test_synthetic_pages_are_deterministic_and_inside_the_page() -> None:
    a, b = synthetic_pages(2, seed=1), synthetic_pages(2, seed=1)
    assert [w.text for w in a[0].words] == [w.text for w in b[0].words]
    assert len(a) == 2
    assert len(a[0].words) > 10
    for word in a[0].words:
        for x, y in word.polygon:
            assert 0 <= x <= 1
            assert 0 <= y <= 1


def test_synthetic_words_cover_ink() -> None:
    page = synthetic_pages(1)[0]
    word = page.words[0]
    w, h = page.image.size
    (x0, y0), _, (x1, y1), _ = word.polygon
    crop = page.image.convert("L").crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
    assert np.asarray(crop).min() < 100  # some dark ink inside the box


def test_parse_annotation_groups_and_skips_empty_words() -> None:
    data = {
        "form": [
            {
                "id": 4,
                "words": [
                    {"box": [0, 0, 10, 20], "text": "Date:"},
                    {"box": [0, 0, 1, 1], "text": " "},
                ],
            },
            {"id": 9, "words": [{"box": [50, 50, 100, 100], "text": "x"}]},
        ]
    }
    words = parse_annotation(data, width=100, height=200)
    assert [(w.text, w.group) for w in words] == [("Date:", 4), ("x", 9)]
    assert words[1].polygon == ((0.5, 0.25), (1.0, 0.25), (1.0, 0.5), (0.5, 0.5))


def _fake_funsd_zip(path: Path, extra_member: str | None = None) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (40, 20), "white").save(buf, format="PNG")
    ann = {"form": [{"id": 0, "words": [{"box": [2, 2, 10, 8], "text": "hi"}]}]}
    with zipfile.ZipFile(path, "w") as zf:
        for split in ("training_data", "testing_data"):
            zf.writestr(f"dataset/{split}/images/0001.png", buf.getvalue())
            zf.writestr(f"dataset/{split}/annotations/0001.json", json.dumps(ann))
        zf.writestr("__MACOSX/dataset/._junk", b"x")
        if extra_member:
            zf.writestr(extra_member, b"x")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_ensure_funsd_downloads_verifies_and_loads(tmp_path: Path) -> None:
    src = tmp_path / "src.zip"
    digest = _fake_funsd_zip(src)
    cache = tmp_path / "cache"
    root = ensure_funsd(cache, url=src.as_uri(), sha256=digest)
    assert (root / "testing_data" / "annotations" / "0001.json").exists()
    assert not (cache / "funsd" / "__MACOSX").exists()
    pages = list(load_funsd("test", cache_dir=cache))
    assert [p.id for p in pages] == ["0001"]
    assert pages[0].words[0].text == "hi"


def test_ensure_funsd_rejects_bad_checksum(tmp_path: Path) -> None:
    src = tmp_path / "src.zip"
    _fake_funsd_zip(src)
    with pytest.raises(ValueError, match="checksum"):
        ensure_funsd(tmp_path / "cache", url=src.as_uri(), sha256="0" * 64)
    assert not (tmp_path / "cache" / "funsd" / "dataset.zip").exists()


def test_ensure_funsd_refuses_path_traversal(tmp_path: Path) -> None:
    src = tmp_path / "src.zip"
    digest = _fake_funsd_zip(src, extra_member="dataset/../../evil.txt")
    with pytest.raises(ValueError, match="unsafe"):
        ensure_funsd(tmp_path / "cache", url=src.as_uri(), sha256=digest)


def test_unknown_split_and_dataset() -> None:
    with pytest.raises(ValueError, match="split"):
        next(load_funsd("dev"))
    with pytest.raises(ValueError, match="unknown dataset"):
        load_dataset("nope")


def test_load_dataset_synthetic_limit() -> None:
    assert len(list(load_dataset("synthetic", limit=2))) == 2


def test_interrupted_extraction_is_redone(tmp_path: Path) -> None:
    src = tmp_path / "src.zip"
    digest = _fake_funsd_zip(src)
    cache = tmp_path / "cache"
    # leftovers of an extraction that died half way must not count as a finished dataset
    (cache / "funsd" / "staging" / "dataset" / "testing_data" / "annotations").mkdir(parents=True)
    root = ensure_funsd(cache, url=src.as_uri(), sha256=digest)
    assert (root / "training_data" / "annotations" / "0001.json").exists()
    assert not (cache / "funsd" / "staging").exists()
