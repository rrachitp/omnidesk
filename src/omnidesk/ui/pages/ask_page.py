"""Ask page: one question across documents, photos and recordings, with cited sources and the agent trace."""
from __future__ import annotations

import re

from PySide6.QtCore import QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication, QPixmap
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPlainTextEdit, QProgressBar, QScrollArea, QSizePolicy, QSplitter, QVBoxLayout,
    QWidget,
)

from ...core.agent import Answer, Step
from ...core.audio import fmt_time
from ...core.llm import PROVIDERS
from ...core.models import Hit
from ..kit.icons import set_icon
from ..kit.widgets import Card, Chip, GlyphLabel, SegmentedControl, button, label
from ..kit.worker import Worker, run_in_thread

SUGGESTIONS = [
    "What is the guest WiFi password?",
    "What did Raj say about next year's flour prices on the call?",
    "How many paid holiday days do full-time staff get?",
    "When is the summer berry festival?",
]
MOD_ICON = {"document": "document", "image": "eye", "audio": "pulse"}
MOD_NAME = {"document": "Document", "image": "Photo", "audio": "Recording"}
STEP_ICON = {"route": "filter", "search": "search", "open": "open", "list": "library", "llm": "brain",
             "fallback": "warning"}


def linkify(md: str) -> str:
    return re.sub(r"\[(\d{1,2})\](?!\()", r"[\\[\1\\]](cite:\1)", md)


class Composer(QPlainTextEdit):
    submitted = Signal()

    def __init__(self):
        super().__init__()
        self.setProperty("composer", True)
        self.setPlaceholderText("Ask about your documents, photos and recordings…   (Enter to send)")
        self.setFixedHeight(52)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter) and not (e.modifiers() & Qt.ShiftModifier):
            self.submitted.emit()
            return
        super().keyPressEvent(e)


class Bubble(QWidget):
    cite = Signal(int)

    def __init__(self, role: str, text: str = ""):
        super().__init__()
        self.role = role
        self.raw = text
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 4, 0, 4)
        self.frame = QFrame()
        self.frame.setProperty("bubble", role)
        self.frame.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        bl = QVBoxLayout(self.frame)
        bl.setContentsMargins(16, 12, 16, 12)
        self.body = label("", wrap=True)
        self.body.setTextFormat(Qt.MarkdownText)
        self.body.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self.body.linkActivated.connect(lambda h: h.startswith("cite:") and self.cite.emit(int(h[5:])))
        bl.addWidget(self.body)
        if role == "assistant":
            av = GlyphLabel("sparkle", 13, "primary")
            av.setFixedSize(34, 34)
            outer.addWidget(av, 0, Qt.AlignTop)
            outer.addWidget(self.frame, 1)
            outer.addSpacing(60)
            self.meta = QHBoxLayout()
            self.meta.setSpacing(6)
            self.busy = QProgressBar()
            self.busy.setRange(0, 0)
            self.busy.setFixedWidth(90)
            self.meta.addWidget(self.busy)
            self.meta.addStretch(1)
            self.copy = button("", "icon", icon="copy", tooltip="Copy answer")
            self.copy.clicked.connect(lambda: QGuiApplication.clipboard().setText(self.raw))
            self.copy.hide()
            self.meta.addWidget(self.copy)
            bl.addLayout(self.meta)
        else:
            outer.addStretch(1)
            outer.addWidget(self.frame, 0)
        self.set_text(text)

    def set_text(self, t: str):
        self.raw = t
        md = t.replace("\n• ", "\n\n• ") if self.role == "assistant" else t
        self.body.setText(linkify(md) if self.role == "assistant" else md or "…")

    def finish(self, a: Answer):
        self.busy.hide()
        self.set_text(a.text)
        chips = [Chip(f"{a.latency_ms / 1000:.2f}s", "chip"), Chip("offline" if a.mode == "offline" else a.mode,
                                                                   "primary")]
        if a.route != "any":
            chips.append(Chip(f"routed: {a.route}", "chip"))
        if a.error:
            chips.append(Chip("LLM failed → offline", "warning"))
        for i, c in enumerate(chips):
            self.meta.insertWidget(i, c)
        self.copy.show()


class SourceCard(Card):
    def __init__(self, n: int, h: Hit):
        super().__init__("true", padding=12, spacing=6)
        self.n = n
        top = QHBoxLayout()
        top.addWidget(Chip(str(n), "primary"))
        top.addWidget(GlyphLabel(MOD_ICON[h.item.modality], 11, "primary"))
        t = label(h.item.title, "title")
        t.setStyleSheet("font-size: 10pt;")
        t.setWordWrap(True)
        top.addWidget(t, 1)
        ob = button("", "icon", icon="open", tooltip="Open file")
        ob.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(h.item.path)))
        top.addWidget(ob)
        self.add(top)
        meta = [MOD_NAME[h.item.modality]]
        if h.chunk.start is not None:
            meta.append(f"at {fmt_time(h.chunk.start)}")
            if h.chunk.meta.get("speakers"):
                meta.append(", ".join(h.chunk.meta["speakers"]))
        elif h.chunk.locator and h.chunk.locator != "image":
            meta.append(h.chunk.locator)
        meta.append("matched: " + (", ".join(h.why) or "-"))
        self.add(label(" · ".join(meta), "caption", wrap=True))
        if h.item.modality == "image" and h.item.meta.get("thumb"):
            pic = QLabel()
            pm = QPixmap(h.item.meta["thumb"])
            if not pm.isNull():
                pic.setPixmap(pm.scaledToWidth(240, Qt.SmoothTransformation))
                self.add(pic)
            text = h.item.meta.get("caption") or (h.item.meta.get("ocr") or "").replace("\n", " / ")
        else:
            text = re.sub(r"(?m)^#{1,6}\s*", "", h.chunk.text.strip())
        snip = label(text[:320] + (" …" if len(text) > 320 else ""), "muted", wrap=True)
        snip.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.add(snip)


class SidePanel(QWidget):
    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 22, 20, 16)
        head = QHBoxLayout()
        head.addWidget(GlyphLabel("library", 12, "primary"))
        head.addWidget(label("Sources", "title"), 1)
        lay.addLayout(head)
        self.hint = label("Sources for the answer appear here - passages, photos with the text found in them, "
                          "and recording timestamps.", "muted", wrap=True)
        lay.addWidget(self.hint)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        inner = QWidget()
        self.list = QVBoxLayout(inner)
        self.list.setContentsMargins(0, 0, 6, 0)
        self.list.setSpacing(10)
        self.list.addStretch(1)
        self.scroll.setWidget(inner)
        lay.addWidget(self.scroll, 3)
        th = QHBoxLayout()
        th.addWidget(GlyphLabel("robot", 12, "primary"))
        th.addWidget(label("Agent trace", "title"), 1)
        lay.addLayout(th)
        self.trace = QVBoxLayout()
        self.trace.setSpacing(4)
        self.trace.addStretch(1)
        tw = QWidget()
        tw.setLayout(self.trace)
        lay.addWidget(tw, 1)
        self.cards: list[SourceCard] = []
        self.steps: list[QWidget] = []

    def show_sources(self, hits: list[Hit]):
        for c in self.cards:
            c.deleteLater()
        self.cards = []
        self.hint.setVisible(not hits)
        for i, h in enumerate(hits, 1):
            c = SourceCard(i, h)
            self.list.insertWidget(self.list.count() - 1, c)
            self.cards.append(c)

    def clear_trace(self):
        for w in self.steps:
            w.deleteLater()
        self.steps = []

    def add_step(self, st: Step):
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(GlyphLabel(STEP_ICON.get(st.kind, "info"), 10, "primary"))
        h.addWidget(label(st.title + (f"  ·  {st.ms} ms" if st.ms else ""), "caption"), 1)
        row.setToolTip(st.detail)
        self.trace.insertWidget(self.trace.count() - 1, row)
        self.steps.append(row)

    def focus(self, n: int):
        for c in self.cards:
            if c.n == n:
                self.scroll.ensureWidgetVisible(c, 0, 20)


class AskPage(QWidget):
    def __init__(self, engine, shell):
        super().__init__()
        self.engine, self.shell = engine, shell
        self.worker: Worker | None = None
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Horizontal)
        root.addWidget(split)
        chat = QWidget()
        cl = QVBoxLayout(chat)
        cl.setContentsMargins(28, 22, 16, 18)
        cl.setSpacing(12)
        head = QHBoxLayout()
        col = QVBoxLayout()
        col.addWidget(label("Ask your library", "headline"))
        chips = QHBoxLayout()
        self.mode_chip = Chip("", "primary")
        self.lib_chip = Chip("", "chip")
        chips.addWidget(self.mode_chip)
        chips.addWidget(self.lib_chip)
        chips.addStretch(1)
        col.addLayout(chips)
        head.addLayout(col, 1)
        nb = button("New chat", "outlined", icon="add")
        nb.clicked.connect(self.new_chat)
        head.addWidget(nb)
        cl.addLayout(head)
        self.filter = SegmentedControl([("any", "Everything"), ("document", "Documents"), ("image", "Photos"),
                                        ("audio", "Recordings")], "any")
        cl.addWidget(self.filter)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        inner = QWidget()
        self.msgs = QVBoxLayout(inner)
        self.msgs.setContentsMargins(0, 8, 10, 8)
        self.msgs.addStretch(1)
        self.scroll.setWidget(inner)
        self.scroll.verticalScrollBar().rangeChanged.connect(lambda _a, b: self.scroll.verticalScrollBar().setValue(b))
        cl.addWidget(self.scroll, 1)
        self.welcome = self._welcome()
        self.msgs.insertWidget(0, self.welcome)
        comp = QHBoxLayout()
        self.composer = Composer()
        self.composer.submitted.connect(self.send)
        comp.addWidget(self.composer, 1)
        self.send_btn = button("", "fab", icon="send", tooltip="Send")
        self.send_btn.clicked.connect(self.send)
        comp.addWidget(self.send_btn, 0, Qt.AlignBottom)
        cl.addLayout(comp)
        split.addWidget(chat)
        self.side = SidePanel()
        self.side.setMinimumWidth(320)
        split.addWidget(self.side)
        split.setSizes([880, 400])
        self.last: Answer | None = None
        self.refresh_header()

    def _welcome(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 30, 0, 20)
        lay.addWidget(GlyphLabel("sparkle", 28, "primary"), 0, Qt.AlignHCenter)
        t = label("One question, all your files", "headline")
        t.setAlignment(Qt.AlignCenter)
        lay.addWidget(t)
        d = label("Documents, the text inside your photos and what was said in recordings - searched together, "
                  "on your machine.", "muted", wrap=True)
        d.setAlignment(Qt.AlignCenter)
        lay.addWidget(d)
        for s in SUGGESTIONS:
            b = button(s, "outlined", icon="chat")
            b.clicked.connect(lambda _=False, q=s: self.ask(q))
            lay.addWidget(b, 0, Qt.AlignHCenter)
        return w

    def refresh_header(self):
        s = self.engine.settings
        self.mode_chip.setText(PROVIDERS[s.provider].split(" (")[0] + (f" · {s.model}" if s.model else ""))
        st = self.engine.stats()
        self.lib_chip.setText(f"{st['document']} documents · {st['image']} photos · {st['audio']} recordings")

    def send(self):
        q = self.composer.toPlainText().strip()
        if q:
            self.composer.clear()
            self.ask(q)

    def ask(self, q: str):
        if self.worker and self.worker.isRunning():
            return
        if not self.engine.index.chunks:
            self.shell.toast("Your library is empty - add files on the Library page first.", "warning")
            return
        self.welcome.hide()
        self.msgs.insertWidget(self.msgs.count() - 1, Bubble("user", q))
        self.current = Bubble("assistant")
        self.current.cite.connect(self.side.focus)
        self.msgs.insertWidget(self.msgs.count() - 1, self.current)
        self.side.clear_trace()
        set_icon(self.send_btn, "stop", "on_primary")
        mod = self.filter.current

        def job(w: Worker):
            return self.engine.ask(q, on_step=w.message.emit, stop=w.stop_event, modality=mod)

        self.worker = run_in_thread(job, on_result=self._done, on_error=self._fail, on_message=self.side.add_step)

    def _done(self, a: Answer):
        self.last = a
        self.current.finish(a)
        self.side.show_sources(a.sources)
        set_icon(self.send_btn, "send", "on_primary")
        if a.error:
            self.shell.toast(f"LLM unavailable - answered offline. {a.error[:100]}", "warning", 5000)

    def _fail(self, msg: str):
        self.current.busy.hide()
        self.current.set_text(f"⚠️ {msg}")
        set_icon(self.send_btn, "send", "on_primary")
        self.shell.toast(msg, "error")

    def new_chat(self):
        for i in reversed(range(self.msgs.count() - 1)):
            w = self.msgs.itemAt(i).widget()
            if w is not None and w is not self.welcome:
                w.deleteLater()
        self.side.show_sources([])
        self.side.clear_trace()
        self.welcome.show()
