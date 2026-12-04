"""Data model shared by every modality."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

MODALITIES = ("document", "image", "audio")


@dataclass
class Item:
    """One file in the library."""

    id: str
    path: str
    modality: str               # document | image | audio
    title: str
    mtime: float
    size: int
    meta: dict = field(default_factory=dict)   # pages, exif, colours, duration, speakers, ocr chars...

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Chunk:
    """A searchable piece of an item: a passage, an image description, a transcript window."""

    id: str
    item_id: str
    modality: str
    text: str
    locator: str = ""           # "p.3", "00:41-01:20", "image"
    start: float | None = None  # seconds, for audio
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Hit:
    chunk: Chunk
    item: Item
    score: float
    why: list[str] = field(default_factory=list)   # which retrievers matched: bm25 / dense / clip

    @property
    def label(self) -> str:
        loc = f" · {self.chunk.locator}" if self.chunk.locator and self.chunk.locator != "image" else ""
        return f"{self.item.title}{loc}"
