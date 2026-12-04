"""Text utilities: tokenising, BM25, hashing embeddings and chunking."""
from __future__ import annotations

import math
import re
import zlib
from collections import Counter

import numpy as np

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
STOPWORDS = set("""a an and are as at be but by for from has have how i if in into is it its of on or
that the their there these this to was were what when where which who why will with you your do does
did can could should would about than then them they we our us not no me my any all""".split())


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def stem(t: str) -> str:
    """Very light suffix stripping so 'receipts' matches 'receipt' and 'meetings' matches 'meeting'."""
    for suf in ("ies", "es", "s"):
        if len(t) > 4 and t.endswith(suf) and not t.endswith("ss"):
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


def terms(text: str) -> list[str]:
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


class BM25:
    """Okapi BM25 with an inverted index."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        tf = [Counter(terms(d)) for d in docs]
        self.lengths = np.array([sum(c.values()) for c in tf], dtype=np.float32)
        self.avgdl = float(self.lengths.mean()) if len(tf) else 0.0
        df: Counter = Counter()
        for c in tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, c in enumerate(tf):
            for t, f in c.items():
                self.postings.setdefault(t, []).append((i, f))
        self.n = n

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float32)
        for t in set(terms(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, f in self.postings[t]:
                denom = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avgdl or 1))
                out[i] += idf * f * (self.k1 + 1) / denom
        return out


def normalize_rows(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class HashingEmbedder:
    """Dependency-free text vectors: hashed unigrams, bigrams and character trigrams.

    Much weaker than a neural embedder, but instant and fully offline - it gives
    fuzzy matching (typos, word forms) on top of BM25's exact terms.
    """

    name = "hashing"

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _features(self, text: str):
        toks = [stem(t) for t in tokenize(text)]
        for t in toks:
            if t in STOPWORDS:
                continue
            yield t, 1.0
            if len(t) > 4:
                for i in range(len(t) - 2):
                    yield "#" + t[i:i + 3], 0.25
        for a, b in zip(toks, toks[1:]):
            yield a + "_" + b, 0.6

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat, w in self._features(text):
                h = zlib.crc32(feat.encode())
                out[row, h % self.dim] += w if (h >> 31) & 1 else -w
        return normalize_rows(np.sign(out) * np.log1p(np.abs(out)))


def chunk_text(text: str, size: int = 700, overlap: int = 120) -> list[str]:
    """Split on paragraphs, then sentences, packing pieces up to ``size`` characters."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for p in paras:
        if len(p) <= size:
            units.append(p)
        else:
            units += [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]
    chunks, cur = [], ""
    for u in units:
        if cur and len(cur) + len(u) + 2 > size:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            cur = (tail.split(" ", 1)[-1] + "\n" if tail else "") + u
        else:
            cur = f"{cur}\n\n{u}" if cur else u
    if cur:
        chunks.append(cur)
    return chunks


def best_sentences(text: str, query: str, n: int = 2) -> str:
    """Pick the sentences of ``text`` that share the most query terms (for extractive answers)."""
    q = set(terms(query))
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.strip()) > 3]
    if not sents:
        return text.strip()[:300]
    scored = sorted(enumerate(sents), key=lambda x: (-len(q & set(terms(x[1]))), x[0]))
    keep = sorted(i for i, _ in scored[:n])
    return " ".join(sents[i] for i in keep)
