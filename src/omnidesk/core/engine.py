"""OmniEngine: ingest files of any kind, search them together, answer questions."""
from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import Settings, app_home
from . import audio, documents, images
from .agent import Answer, Assistant, Step
from .embedders import clip_installed, get_clip, make_text_embedder
from .index import LibraryIndex
from .models import Chunk, Hit, Item
from .text import HashingEmbedder, chunk_text

Progress = Callable[[int, int, str], None]


def modality_of(path: Path) -> str | None:
    ext = path.suffix.lower()
    if ext in images.IMAGE_EXTS:
        return "image"
    if ext in audio.AUDIO_EXTS or ext in audio.TRANSCRIPT_EXTS:
        return "audio"
    if ext in documents.DOC_EXTS:
        return "document"
    return None


def expand(paths: list[str | Path]) -> list[Path]:
    """Files under the given paths that OmniDesk understands. Transcript / caption sidecars of
    audio and image files are skipped (they are read together with their media file)."""
    out: list[Path] = []
    for p in map(Path, paths):
        files = sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p]
        for f in files:
            if f.name.startswith(".") or modality_of(f) is None:
                continue
            ext = f.suffix.lower()
            if ext in audio.TRANSCRIPT_EXTS and any(f.with_suffix(a).exists() for a in audio.AUDIO_EXTS):
                continue
            if ext == ".txt" and (any(f.with_suffix(e).exists() for e in images.IMAGE_EXTS) or
                                  any(Path(str(f)[:-4]).suffix.lower() == e for e in images.IMAGE_EXTS)):
                continue
            out.append(f)
    return list(dict.fromkeys(out))


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    chunks: int = 0
    seconds: float = 0.0


class OmniEngine:
    def __init__(self, settings: Settings | None = None, home: str | Path | None = None):
        self.home = Path(home) if home else app_home()
        self.home.mkdir(parents=True, exist_ok=True)
        self.settings_path = self.home / "settings.json"
        self.settings = settings or Settings.load(self.settings_path)
        self.index = LibraryIndex(self.home / "index")
        self._embedder = None
        self.assistant = Assistant(self)
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ components
    @property
    def embedder(self):
        if self._embedder is None:
            try:
                self._embedder = make_text_embedder(self.settings.embedder, self.settings.base_url or
                                                    "http://localhost:11434")
            except Exception:
                self._embedder = HashingEmbedder()
        return self._embedder

    def clip(self):
        if not (self.settings.use_clip and clip_installed()):
            return None
        return get_clip()

    def capabilities(self) -> dict[str, bool]:
        return {"ocr": images.ocr_available(), "clip": clip_installed(), "whisper": audio.whisper_available()}

    def update_settings(self, s: Settings) -> bool:
        """Apply settings; returns True when the library must be re-indexed."""
        needs = (s.embedder != self.settings.embedder or s.chunk_size != self.settings.chunk_size or
                 s.use_ocr != self.settings.use_ocr)
        self.settings = s
        s.save(self.settings_path)
        self._embedder = None
        return needs

    # ------------------------------------------------------------------ ingest
    @staticmethod
    def item_id(path: Path) -> str:
        return hashlib.sha1(str(path.resolve()).lower().encode()).hexdigest()[:16]

    def _build(self, path: Path, modality: str) -> tuple[Item, list[Chunk], Path | None]:
        st = path.stat()
        iid = self.item_id(path)
        item = Item(iid, str(path.resolve()), modality, path.stem, st.st_mtime, st.st_size)
        chunks: list[Chunk] = []
        if modality == "document":
            pages = documents.load_pages(path)
            item.title = documents.title_of(path, pages[0][1] if pages else "")
            item.meta["pages"] = len(pages)
            for pno, text in pages:
                for j, piece in enumerate(chunk_text(text, self.settings.chunk_size)):
                    chunks.append(Chunk(f"{iid}:{pno}:{j}", iid, modality, piece,
                                        f"p.{pno}" if len(pages) > 1 else ""))
        elif modality == "image":
            desc, meta = images.describe(path, self.settings.use_ocr)
            item.meta.update(meta)
            item.title = (meta.get("caption") or "").split("\n")[0][:60] or path.stem.replace("_", " ")
            chunks.append(Chunk(f"{iid}:img", iid, modality, desc, "image"))
            thumb = self.home / "thumbs" / f"{iid}.png"
            images.make_thumbnail(path, thumb)
            item.meta["thumb"] = str(thumb)
        else:
            segs, info = audio.load_segments(path, self.settings.whisper_model)
            item.meta.update(info)
            item.meta["speakers"] = sorted({s.speaker for s in segs if s.speaker})
            item.meta["segments"] = [[round(s.start, 2), round(s.end, 2), s.speaker, s.text] for s in segs]
            item.title = path.stem.replace("_", " ").replace("-", " ")
            for j, (a, b, text, spk) in enumerate(audio.windows(segs)):
                chunks.append(Chunk(f"{iid}:{j}", iid, modality, text, f"{audio.fmt_time(a)}-{audio.fmt_time(b)}",
                                    start=a, meta={"end": b, "speakers": spk}))
        return item, chunks, (path if modality == "image" else None)

    def ingest(self, paths: list[str | Path], progress: Progress | None = None, stop: threading.Event | None = None,
               force: bool = False) -> IngestReport:
        t0 = time.time()
        rep = IngestReport()
        files = expand(paths)
        emb = self.embedder
        if self.index.embedder_name and self.index.embedder_name != emb.name and self.index.chunks:
            force = True  # vectors from another embedder are not comparable - rebuild everything
            files = list(dict.fromkeys(files + [Path(i.path) for i in self.index.items.values()
                                                 if Path(i.path).exists()]))
        clip = self.clip()
        for n, f in enumerate(files, 1):
            if stop is not None and stop.is_set():
                break
            if progress:
                progress(n - 1, len(files), f.name)
            iid = self.item_id(f)
            old = self.index.items.get(iid)
            st = f.stat()
            if old and not force and old.mtime == st.st_mtime and old.size == st.st_size:
                rep.skipped.append(f.name)
                continue
            try:
                item, chunks, img = self._build(f, modality_of(f))
                vecs = emb.embed([f"{item.title}\n{c.text}" for c in chunks]) if chunks else np.zeros((0, 1))
                cv = None
                if img is not None and clip is not None:
                    cv = clip.embed_images([img])[0]
                with self._lock:
                    self.index.add(item, chunks, vecs.astype(np.float32), cv)
                rep.added.append(f.name)
                rep.chunks += len(chunks)
            except Exception as e:  # keep going, report per file
                rep.failed[f.name] = f"{type(e).__name__}: {e}"
        with self._lock:
            self.index.embedder_name = emb.name
            self.index.save()
        if progress:
            progress(len(files), len(files), "done")
        rep.seconds = round(time.time() - t0, 2)
        return rep

    def remove(self, item_id: str) -> None:
        with self._lock:
            self.index.remove(item_id)
            self.index.save()
        (self.home / "thumbs" / f"{item_id}.png").unlink(missing_ok=True)

    def clear(self) -> None:
        with self._lock:
            self.index.clear()

    # ------------------------------------------------------------------ query
    def search(self, query: str, k: int | None = None, modality: str | None = None) -> list[Hit]:
        k = k or self.settings.top_k
        qv = self.embedder.embed([query])[0] if self.index.chunks else None
        cq = None
        if modality in (None, "image") and self.index.clip_ids:
            clip = self.clip()
            if clip is not None:
                cq = clip.embed_text([query])[0]
        with self._lock:
            return self.index.search(query, qv, k, modality, self.settings.dense_weight, cq)

    def ask(self, question: str, on_step: Callable[[Step], None] | None = None, stop=None,
            modality: str | None = None) -> Answer:
        return self.assistant.answer(question, on_step, stop, modality)

    def item_text(self, item_id: str) -> str:
        return "\n\n".join(c.text for c in self.index.chunks if c.item_id == item_id)

    def items(self, modality: str | None = None) -> list[Item]:
        its = [i for i in self.index.items.values() if modality in (None, i.modality)]
        return sorted(its, key=lambda i: i.title.lower())

    def stats(self) -> dict:
        return self.index.stats()
