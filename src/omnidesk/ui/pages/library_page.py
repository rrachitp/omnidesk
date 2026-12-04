"""Library page: add files of any kind and see what OmniDesk extracted from each."""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView, QProgressBar, QTableWidget, QTableWidgetItem, QWidget,
)

from ...core.audio import fmt_time
from ..kit.widgets import Card, DropZone, PageHeader, StatCard, button, label, page_layout
from ..kit.worker import Worker, run_in_thread


def bases() -> list[Path]:
    """Folders that may hold sample_library/ and eval/: cwd, the repo root, or a PyInstaller bundle."""
    out = [Path.cwd(), Path(__file__).resolve().parents[4]]
    if getattr(sys, "_MEIPASS", None):
        out.insert(0, Path(sys._MEIPASS))
    return out


def sample_library() -> Path | None:
    for base in bases():
        p = base / "sample_library"
        if p.exists():
            return p
    return None


def details(it) -> str:
    m = it.meta
    if it.modality == "document":
        return f"{m.get('pages', 1)} page(s)"
    if it.modality == "image":
        ocr = m.get("ocr") or ""
        bits = [f"{m.get('width')}×{m.get('height')}", ", ".join(c for c, _ in m.get("colors", [])[:3])]
        if ocr:
            bits.append(f"OCR {len(ocr.split())} words")
        if m.get("caption"):
            bits.append("caption")
        return " · ".join(bits)
    sp = m.get("speakers") or []
    return f"{fmt_time(m.get('duration', 0))} · {len(sp)} speaker(s) · {m.get('engine', '')}"


class LibraryPage(QWidget):
    changed = Signal()

    def __init__(self, engine, shell):
        super().__init__()
        self.engine, self.shell = engine, shell
        self.worker: Worker | None = None
        lay = page_layout(self)
        hdr = PageHeader("Library", "Documents, photos and recordings - indexed together on this computer.")
        for text, icon, fn, variant in (("Add files", "add", self._add_files, "outlined"),
                                        ("Add folder", "folder", self._add_folder, "outlined"),
                                        ("Load sample library", "sparkle", self._sample, "filled")):
            b = hdr.add_action(button(text, variant, icon=icon))
            b.clicked.connect(fn)
        lay.addWidget(hdr)
        stats = QHBoxLayout()
        stats.setSpacing(10)
        self.s_doc = StatCard("Documents", "0", "document")
        self.s_img = StatCard("Photos", "0", "eye")
        self.s_aud = StatCard("Recordings", "0", "pulse")
        self.s_chunks = StatCard("Searchable chunks", "0", "search")
        for c in (self.s_doc, self.s_img, self.s_aud, self.s_chunks):
            stats.addWidget(c)
        lay.addLayout(stats)
        self.drop = DropZone("Drop files or folders here", "PDF · Word · Markdown · HTML · text  |  PNG · JPG · "
                                                           "WEBP  |  MP3 · WAV · M4A · VTT · SRT")
        self.drop.files_dropped.connect(self.ingest)
        self.drop.setMaximumHeight(130)
        lay.addWidget(self.drop)
        prog = Card("tonal", padding=12)
        self.status = label("Unchanged files are skipped when you add a folder again.", "muted")
        prog.add(self.status)
        self.bar = QProgressBar()
        self.bar.hide()
        prog.add(self.bar)
        lay.addWidget(prog)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Type", "Title", "What was extracted", "File"])
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        hh = self.table.horizontalHeader()
        for i, mode in enumerate((QHeaderView.ResizeToContents, QHeaderView.Stretch, QHeaderView.Stretch,
                                  QHeaderView.ResizeToContents)):
            hh.setSectionResizeMode(i, mode)
        lay.addWidget(self.table, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        rm = button("Remove selected", "danger", icon="delete")
        rm.clicked.connect(self._remove)
        row.addWidget(rm)
        lay.addLayout(row)
        self.refresh()

    def refresh(self):
        st = self.engine.stats()
        self.s_doc.set(str(st["document"]))
        self.s_img.set(str(st["image"]), f"{st['clip']} with CLIP vectors" if st["clip"] else "OCR + colours")
        self.s_aud.set(str(st["audio"]))
        self.s_chunks.set(str(st["chunks"]), f"embedder: {st['embedder'] or '-'}")
        items = sorted(self.engine.items(), key=lambda i: (i.modality, i.title.lower()))
        self.table.setRowCount(0)
        for it in items:
            r = self.table.rowCount()
            self.table.insertRow(r)
            for j, v in enumerate((it.modality, it.title, details(it), Path(it.path).name)):
                cell = QTableWidgetItem(v)
                if j == 0:
                    cell.setData(256, it.id)
                self.table.setItem(r, j, cell)

    def _add_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Add files")
        if files:
            self.ingest(files)

    def _add_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Add folder")
        if d:
            self.ingest([d])

    def _sample(self):
        p = sample_library()
        if p is None:
            self.shell.toast("sample_library folder not found next to the app.", "warning")
            return
        self.ingest([str(p)])

    def ingest(self, paths: list[str]):
        if self.worker and self.worker.isRunning():
            return
        self.bar.show()
        self.bar.setRange(0, 0)

        def prog(i, n, msg):
            self.bar.setRange(0, max(1, n))
            self.bar.setValue(i)
            self.status.setText(f"{i}/{n} · {msg}")

        def done(rep):
            self.bar.hide()
            msg = f"Added {len(rep.added)} · unchanged {len(rep.skipped)} · failed {len(rep.failed)} · {rep.seconds}s"
            if rep.failed:
                msg += "\n" + "\n".join(f"• {k}: {v[:140]}" for k, v in list(rep.failed.items())[:4])
            self.status.setText(msg)
            self.refresh()
            self.changed.emit()
            self.shell.toast(msg.split("\n")[0], "warning" if rep.failed else "success", 4500)

        def fail(msg):
            self.bar.hide()
            self.status.setText(msg)
            self.shell.toast(msg, "error")

        self.worker = run_in_thread(lambda w: self.engine.ingest(paths, w.progress.emit, w.stop_event),
                                    on_result=done, on_error=fail, on_progress=prog)

    def _remove(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        for r in rows:
            self.engine.remove(self.table.item(r, 0).data(256))
        if rows:
            self.refresh()
            self.changed.emit()
