"""Photos page: a searchable gallery showing what OmniDesk 'sees' in each picture."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QIcon, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QSplitter, QWidget

from ..kit.widgets import Card, EmptyState, PageHeader, button, label, page_layout


class PhotosPage(QWidget):
    def __init__(self, engine, shell):
        super().__init__()
        self.engine, self.shell = engine, shell
        lay = page_layout(self)
        lay.addWidget(PageHeader("Photos", "Search pictures by the text in them, their caption, colours or - with "
                                           "CLIP installed - by what they show."))
        row = QHBoxLayout()
        self.q = QLineEdit()
        self.q.setPlaceholderText("e.g. receipt total · purple poster · wifi · oven error")
        self.q.returnPressed.connect(self.search)
        row.addWidget(self.q, 1)
        sb = button("Search", "filled", icon="search")
        sb.clicked.connect(self.search)
        row.addWidget(sb)
        cb = button("Show all", "text")
        cb.clicked.connect(lambda: (self.q.clear(), self.refresh()))
        row.addWidget(cb)
        lay.addLayout(row)
        self.empty = EmptyState("eye", "No photos yet", "Add pictures on the Library page.")
        lay.addWidget(self.empty)
        self.split = QSplitter(Qt.Horizontal)
        self.grid = QListWidget()
        self.grid.setViewMode(QListWidget.IconMode)
        self.grid.setIconSize(QSize(180, 140))
        self.grid.setGridSize(QSize(206, 186))
        self.grid.setResizeMode(QListWidget.Adjust)
        self.grid.setMovement(QListWidget.Static)
        self.grid.setWordWrap(True)
        self.grid.currentItemChanged.connect(self._show)
        self.split.addWidget(self.grid)
        self.detail = Card("true", padding=16, spacing=8)
        self.pic = QLabel()
        self.pic.setAlignment(Qt.AlignCenter)
        self.pic.setMinimumHeight(220)
        self.detail.add(self.pic)
        self.title = label("", "title", wrap=True)
        self.detail.add(self.title)
        self.colors = label("", "caption", wrap=True)
        self.detail.add(self.colors)
        self.info = label("", "muted", wrap=True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.detail.add(self.info)
        self.open_btn = button("Open", "outlined", icon="open")
        self.open_btn.clicked.connect(self._open)
        self.detail.add(self.open_btn)
        self.detail.lay.addStretch(1)
        self.split.addWidget(self.detail)
        self.split.setSizes([760, 420])
        lay.addWidget(self.split, 1)
        self.refresh()

    def _fill(self, items, reasons: dict | None = None):
        self.grid.clear()
        for it in items:
            pm = QPixmap(it.meta.get("thumb", ""))
            w = QListWidgetItem(QIcon(pm), it.title[:40])
            w.setData(Qt.UserRole, it.id)
            if reasons and it.id in reasons:
                w.setToolTip("matched: " + reasons[it.id])
            self.grid.addItem(w)
        if self.grid.count():
            self.grid.setCurrentRow(0)

    def refresh(self):
        items = self.engine.items("image")
        self.empty.setVisible(not items)
        self.split.setVisible(bool(items))
        self._fill(items)

    def search(self):
        q = self.q.text().strip()
        if not q:
            self.refresh()
            return
        hits = self.engine.search(q, k=24, modality="image")
        self._fill([h.item for h in hits], {h.item.id: ", ".join(h.why) for h in hits})
        if not hits:
            self.shell.toast("No matching photos.", "info")

    def _show(self, cur, _prev=None):
        if cur is None:
            return
        it = self.engine.index.items.get(cur.data(Qt.UserRole))
        if it is None:
            return
        self._cur = it
        pm = QPixmap(it.meta.get("thumb", ""))
        if not pm.isNull():
            self.pic.setPixmap(pm.scaled(380, 260, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.title.setText(it.title)
        self.colors.setText("Colours: " + " · ".join(f"{n} {sh:.0%}" for n, sh in it.meta.get("colors", [])))
        m = it.meta
        parts = []
        if m.get("caption"):
            parts.append(f"Caption: {m['caption']}")
        parts.append("Text found (OCR): " + (m.get("ocr", "").replace("\n", " / ") or "none"))
        parts.append(f"{m.get('width')}×{m.get('height')} · {m.get('orientation')}")
        if m.get("date"):
            parts.append(f"Taken {m['date']}" + (f" · {m['camera']}" if m.get("camera") else ""))
        self.info.setText("\n\n".join(parts))

    def _open(self):
        if getattr(self, "_cur", None):
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._cur.path))
