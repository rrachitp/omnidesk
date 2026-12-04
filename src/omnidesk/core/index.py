"""One index for every modality: BM25 + text vectors (+ CLIP for images), fused with RRF."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .models import Chunk, Hit, Item
from .text import BM25


def rrf(rankings: list[tuple[np.ndarray, float]], k: int = 60) -> np.ndarray:
    """Weighted Reciprocal Rank Fusion of several score arrays (higher = better)."""
    n = len(rankings[0][0]) if rankings else 0
    out = np.zeros(n, dtype=np.float32)
    for scores, w in rankings:
        if w <= 0 or not len(scores):
            continue
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty(n, dtype=np.float32)
        ranks[order] = np.arange(1, n + 1)
        out += np.where(scores > 0, w / (k + ranks), 0.0)
    return out


class LibraryIndex:
    """Persistent store of items, chunks and their vectors under ``home``."""

    min_similarity = 0.08   # cosine below this is treated as "no vector match"

    def __init__(self, home: Path):
        self.home = Path(home)
        self.items: dict[str, Item] = {}
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        self.embedder_name = ""
        self.clip_ids: list[str] = []          # item ids with a CLIP vector
        self.clip_vectors = np.zeros((0, 0), dtype=np.float32)
        self._bm25: BM25 | None = None
        self.load()

    # ------------------------------------------------------------------ persistence
    def load(self) -> None:
        p = self.home / "library.json"
        if not p.exists():
            return
        d = json.loads(p.read_text(encoding="utf-8"))
        self.items = {i["id"]: Item(**i) for i in d.get("items", [])}
        self.chunks = [Chunk(**c) for c in d.get("chunks", [])]
        self.embedder_name = d.get("embedder", "")
        self.clip_ids = d.get("clip_ids", [])
        v = self.home / "vectors.npy"
        self.vectors = np.load(v) if v.exists() else np.zeros((0, 0), np.float32)
        cv = self.home / "clip.npy"
        self.clip_vectors = np.load(cv) if cv.exists() and self.clip_ids else np.zeros((0, 0), np.float32)
        if len(self.vectors) != len(self.chunks):  # corrupted / partial write: drop vectors, keep text search
            self.vectors = np.zeros((0, 0), np.float32)
        self._bm25 = None

    def save(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        tmp = self.home / "library.tmp"
        tmp.write_text(json.dumps({"items": [i.to_dict() for i in self.items.values()],
                                   "chunks": [c.to_dict() for c in self.chunks], "embedder": self.embedder_name,
                                   "clip_ids": self.clip_ids}), encoding="utf-8")
        np.save(self.home / "vectors.npy", self.vectors)
        if self.clip_ids:
            np.save(self.home / "clip.npy", self.clip_vectors)
        tmp.replace(self.home / "library.json")

    # ------------------------------------------------------------------ mutation
    def add(self, item: Item, chunks: list[Chunk], vecs: np.ndarray, clip_vec: np.ndarray | None = None) -> None:
        self.remove(item.id)
        self.items[item.id] = item
        self.chunks += chunks
        if len(vecs):
            self.vectors = vecs if not len(self.vectors) else np.vstack([self.vectors, vecs])
        if clip_vec is not None:
            self.clip_ids.append(item.id)
            cv = clip_vec.reshape(1, -1)
            self.clip_vectors = cv if not len(self.clip_vectors) else np.vstack([self.clip_vectors, cv])
        self._bm25 = None

    def remove(self, item_id: str) -> None:
        if item_id not in self.items:
            return
        keep = [i for i, c in enumerate(self.chunks) if c.item_id != item_id]
        self.chunks = [self.chunks[i] for i in keep]
        if len(self.vectors):
            self.vectors = self.vectors[keep] if keep else np.zeros((0, self.vectors.shape[1]), np.float32)
        if item_id in self.clip_ids:
            j = self.clip_ids.index(item_id)
            self.clip_ids.pop(j)
            self.clip_vectors = np.delete(self.clip_vectors, j, axis=0)
        del self.items[item_id]
        self._bm25 = None

    def clear(self) -> None:
        self.items, self.chunks, self.clip_ids = {}, [], []
        self.vectors = np.zeros((0, 0), np.float32)
        self.clip_vectors = np.zeros((0, 0), np.float32)
        self._bm25 = None
        for f in ("library.json", "vectors.npy", "clip.npy"):
            (self.home / f).unlink(missing_ok=True)

    # ------------------------------------------------------------------ search
    @property
    def bm25(self) -> BM25:
        if self._bm25 is None:
            self._bm25 = BM25([f"{self.items[c.item_id].title}\n{c.text}" for c in self.chunks])
        return self._bm25

    def search(self, query: str, query_vec: np.ndarray | None, k: int = 6, modality: str | None = None,
               dense_weight: float = 0.5, clip_query: np.ndarray | None = None, per_item: int = 2) -> list[Hit]:
        if not self.chunks:
            return []
        n = len(self.chunks)
        bm = self.bm25.scores(query)
        rankings = [(bm, 1.0 - dense_weight if query_vec is not None else 1.0)]
        dense = np.zeros(n, np.float32)
        if query_vec is not None and len(self.vectors) == n:
            dense = self.vectors @ query_vec
            # only reasonably similar chunks count as vector matches
            dense = np.where(dense >= self.min_similarity, dense, 0.0).astype(np.float32)
            rankings.append((dense, dense_weight))
        clip_scores = np.zeros(n, np.float32)
        if clip_query is not None and len(self.clip_ids):
            sims = self.clip_vectors @ clip_query
            pos = {iid: s for iid, s in zip(self.clip_ids, sims)}
            for i, c in enumerate(self.chunks):
                if c.item_id in pos:
                    clip_scores[i] = float(pos[c.item_id]) + 1.0  # shift to > 0 so RRF counts it
            rankings.append((clip_scores, 1.0))
        fused = rrf(rankings)
        if modality:
            fused = np.where(np.array([c.modality == modality for c in self.chunks]), fused, 0.0)
        hits: list[Hit] = []
        per: dict[str, int] = {}
        for i in np.argsort(-fused):
            if fused[i] <= 0 or len(hits) >= k:
                break
            c = self.chunks[i]
            if per.get(c.item_id, 0) >= per_item:
                continue
            per[c.item_id] = per.get(c.item_id, 0) + 1
            why = [name for name, arr in (("keywords", bm), ("semantic", dense), ("clip", clip_scores)) if arr[i] > 0]
            hits.append(Hit(c, self.items[c.item_id], float(fused[i]), why))
        return hits

    def stats(self) -> dict:
        by = {"document": 0, "image": 0, "audio": 0}
        for it in self.items.values():
            by[it.modality] = by.get(it.modality, 0) + 1
        return {"items": len(self.items), "chunks": len(self.chunks), **by, "clip": len(self.clip_ids),
                "embedder": self.embedder_name}
