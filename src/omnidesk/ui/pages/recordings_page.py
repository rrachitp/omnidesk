"""Recordings page: transcripts with timestamps and speakers, searchable."""
from __future__ import annotations

import html

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QHBoxLayout, QLineEdit, QListWidget, QListWidgetItem, QSplitter, QTextBrowser, QVBoxLayout, QWidget,
)

from ...core.audio import fmt_time
from ..kit.theme import ThemeManager
from ..kit.widgets import EmptyState, PageHeader, button, label, page_layout


class RecordingsPage(QWidget):
    def __init__(self, engine, shell):
        super().__init__()
        self.engine, self.shell = engine, shell
        lay = page_layout(self)
        lay.addWidget(PageHeader("Recordings", "Meetings, calls and voice memos: transcribed locally with Whisper, "
                                               "or imported from .vtt / .srt transcripts."))
        self.empty = EmptyState("pulse", "No recordings yet",
                                "Add audio files (needs faster-whisper) or .vtt / .srt transcripts on the Library page.")
        lay.addWidget(self.empty)
        self.split = QSplitter(Qt.Horizontal)
        self.list = QListWidget()
        self.list.currentItemChanged.connect(self._show)
        self.split.addWidget(self.list)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        self.title = label("", "title")
        top.addWidget(self.title, 1)
        self.find = QLineEdit()
        self.find.setPlaceholderText("Highlight words…")
        self.find.textChanged.connect(lambda _: self._render())
        self.find.setFixedWidth(220)
        top.addWidget(self.find)
        ob = button("Open file", "outlined", icon="open")
        ob.clicked.connect(self._open)
        top.addWidget(ob)
        rl.addLayout(top)
        self.meta = label("", "caption")
        rl.addWidget(self.meta)
        self.view = QTextBrowser()
        rl.addWidget(self.view, 1)
        self.split.addWidget(right)
        self.split.setSizes([300, 900])
        lay.addWidget(self.split, 1)
        self._cur = None
        ThemeManager.instance().changed.connect(lambda *_: self._render())
        self.refresh()

    def refresh(self):
        items = self.engine.items("audio")
        self.empty.setVisible(not items)
        self.split.setVisible(bool(items))
        self.list.clear()
        for it in items:
            w = QListWidgetItem(f"{it.title}\n{fmt_time(it.meta.get('duration', 0))} · "
                                f"{', '.join(it.meta.get('speakers', [])) or 'no speaker labels'}")
            w.setData(Qt.UserRole, it.id)
            self.list.addItem(w)
        if self.list.count():
            self.list.setCurrentRow(0)

    def _show(self, cur, _prev=None):
        if cur is None:
            return
        self._cur = self.engine.index.items.get(cur.data(Qt.UserRole))
        self._render()

    def _render(self):
        it = self._cur
        if it is None:
            return
        s = ThemeManager.instance().scheme
        self.title.setText(it.title)
        self.meta.setText(f"{fmt_time(it.meta.get('duration', 0))} · source: {it.meta.get('engine', '')} · "
                          f"{len(it.meta.get('segments', []))} segments")
        words = [w.lower() for w in self.find.text().split() if len(w) > 1]
        palette = [s.primary, s.tertiary, s.success, s.warning, s.error]
        speakers = {sp: palette[i % len(palette)] for i, sp in enumerate(it.meta.get("speakers", []))}
        rows = []
        for start, _end, spk, text in it.meta.get("segments", []):
            t = html.escape(text)
            for w in words:
                lo = t.lower()
                i = lo.find(w)
                if i >= 0:
                    t = t[:i] + f"<span style='background:{s.primary_container};color:{s.on_primary_container}'>" \
                        + t[i:i + len(w)] + "</span>" + t[i + len(w):]
            who = f"<b style='color:{speakers.get(spk, s.on_surface)}'>{html.escape(spk)}</b> " if spk else ""
            rows.append(f"<p><span style='color:{s.on_surface_variant};font-family:Consolas,monospace'>"
                        f"{fmt_time(start)}</span>&nbsp;&nbsp;{who}{t}</p>")
        self.view.setHtml("".join(rows))

    def _open(self):
        if self._cur:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._cur.path))
