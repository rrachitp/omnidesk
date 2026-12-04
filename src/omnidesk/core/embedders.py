"""Optional neural embedders.

* Text: ``fastembed`` (ONNX, no PyTorch; BAAI/bge-small-en-v1.5) or an
  Ollama embedding model (``ollama pull nomic-embed-text``).
* Images: ``fastembed`` CLIP ViT-B/32 - image and text towers share one
  vector space, so a typed query can be compared with photos directly.

All are lazy and optional; :func:`make_text_embedder` falls back to the
built-in hashing embedder when nothing else is available.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .text import HashingEmbedder, normalize_rows


class FastEmbedText:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self.m = TextEmbedding(model)
        self.name = f"fastembed:{model}"

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        return normalize_rows(np.array(list(self.m.embed(texts)), dtype=np.float32))


class OllamaText:
    def __init__(self, model: str = "nomic-embed-text", base_url: str = "http://localhost:11434"):
        self.model, self.url = model, base_url.rstrip("/") + "/api/embed"
        self.name = f"ollama:{model}"
        self.embed(["ping"])  # fail fast if the server/model is missing

    def embed(self, texts: list[str]) -> np.ndarray:
        import httpx

        out = []
        for i in range(0, len(texts), 32):
            r = httpx.post(self.url, json={"model": self.model, "input": texts[i:i + 32]}, timeout=120)
            r.raise_for_status()
            out += r.json()["embeddings"]
        return normalize_rows(np.array(out, dtype=np.float32)) if out else np.zeros((0, 768), np.float32)


def make_text_embedder(kind: str = "hashing", base_url: str = "http://localhost:11434"):
    """``hashing`` | ``fastembed`` | ``ollama`` | ``auto`` (fastembed if installed, else hashing)."""
    if kind == "fastembed":
        return FastEmbedText()
    if kind == "ollama":
        return OllamaText(base_url=base_url)
    if kind == "auto":
        try:
            return FastEmbedText()
        except Exception:
            return HashingEmbedder()
    return HashingEmbedder()


class Clip:
    """CLIP image + text towers through fastembed (ONNX)."""

    IMAGE = "Qdrant/clip-ViT-B-32-vision"
    TEXT = "Qdrant/clip-ViT-B-32-text"

    def __init__(self):
        from fastembed import ImageEmbedding, TextEmbedding

        self.img = ImageEmbedding(self.IMAGE)
        self.txt = TextEmbedding(self.TEXT)
        self.name = "clip-vit-b-32"

    def embed_images(self, paths: list[Path]) -> np.ndarray:
        return normalize_rows(np.array(list(self.img.embed([str(p) for p in paths])), dtype=np.float32))

    def embed_text(self, texts: list[str]) -> np.ndarray:
        return normalize_rows(np.array(list(self.txt.embed(texts)), dtype=np.float32))


@lru_cache(maxsize=1)
def get_clip() -> Clip | None:
    try:
        return Clip()
    except Exception:
        return None


def clip_installed() -> bool:
    try:
        import fastembed  # noqa: F401
    except ImportError:
        return False
    return True
