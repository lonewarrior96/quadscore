from __future__ import annotations

from importlib import metadata
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from PIL import Image

    from quadscore.types import EngineInfo, Word


class EngineUnavailable(RuntimeError):
    """The engine's package or binary is not installed."""


class Engine(Protocol):
    info: EngineInfo

    def recognize(self, image: Image.Image) -> list[Word]:
        """Words in the engine's own output order, polygons relative to ``image``."""
        ...


def package_version(dist: str) -> str:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "unknown"
