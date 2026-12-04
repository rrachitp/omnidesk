"""Settings: appearance, assistant model, retrieval, local AI capabilities, storage."""
from __future__ import annotations

from dataclasses import asdict

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLineEdit, QMessageBox, QSpinBox, QWidget

from ... import __version__
from ...config import Settings
from ...core.llm import DEFAULT_MODELS, PROVIDERS, make_chat
from ..kit.appearance import AppearanceCard
from ..kit.forms import FormRow, LabeledSlider
from ..kit.widgets import Card, Chip, PageHeader, button, label, page_layout, scroll_page
from ..kit.worker import run_in_thread

CAPS = {
    "ocr": ("Text in photos (OCR)", "pip install rapidocr-onnxruntime"),
    "clip": ("Search photos by content (CLIP)", "pip install fastembed"),
    "whisper": ("Transcribe audio (Whisper)", "pip install faster-whisper"),
}


class SettingsPage(QWidget):
    saved = Signal(bool)

    def __init__(self, engine, shell):
        super().__init__()
        self.engine, self.shell = engine, shell
        outer = page_layout(self, margins=0, spacing=0)
        inner = QWidget()
        lay = page_layout(inner)
        outer.addWidget(scroll_page(inner))
        s = engine.settings
        hdr = PageHeader("Settings", "Everything runs on this computer unless you pick a cloud model.")
        sb = hdr.add_action(button("Save changes", "filled", icon="save"))
        sb.clicked.connect(self.save)
        lay.addWidget(hdr)
        lay.addWidget(AppearanceCard())

        m = Card("true", padding=20, spacing=6)
        m.add(label("Assistant", "title"))
        m.add(label("Offline mode needs nothing installed. With Ollama the assistant becomes a tool-calling agent "
                    "that decides what to search and cites what it used - still fully local.", "muted", wrap=True))
        self.provider = QComboBox()
        for k, v in PROVIDERS.items():
            self.provider.addItem(v, k)
        self.provider.setCurrentIndex(max(0, self.provider.findData(s.provider)))
        self.provider.currentIndexChanged.connect(self._prov)
        m.add(FormRow("Provider", self.provider))
        self.model = QLineEdit(s.model)
        self.model.setPlaceholderText("default for the provider")
        m.add(FormRow("Model", self.model, "Needs tool calling: qwen2.5:7b, llama3.1:8b, gpt-4o-mini, claude-haiku-5-5"))
        self.base_url = QLineEdit(s.base_url)
        self.base_url.setPlaceholderText("default")
        m.add(FormRow("Base URL", self.base_url))
        self.api_key = QLineEdit(s.api_key)
        self.api_key.setEchoMode(QLineEdit.Password)
        self.api_key.setPlaceholderText("or OPENAI_API_KEY / ANTHROPIC_API_KEY")
        m.add(FormRow("API key", self.api_key, "Stored locally in settings.json"))
        self.steps = QSpinBox()
        self.steps.setRange(1, 8)
        self.steps.setValue(s.max_steps)
        m.add(FormRow("Max tool rounds", self.steps, "", 120))
        tr = QHBoxLayout()
        tb = button("Test connection", "outlined", icon="network")
        tb.clicked.connect(self.test)
        tr.addWidget(tb)
        self.test_chip = Chip("not tested", "chip")
        tr.addWidget(self.test_chip)
        tr.addStretch(1)
        m.add(tr)
        lay.addWidget(m)

        r = Card("true", padding=20, spacing=6)
        r.add(label("Search", "title"))
        self.embedder = QComboBox()
        for k, v in (("hashing", "Hashing (instant, offline)"), ("fastembed", "fastembed bge-small (semantic)"),
                     ("ollama", "Ollama nomic-embed-text"), ("auto", "Auto (fastembed if installed)")):
            self.embedder.addItem(v, k)
        self.embedder.setCurrentIndex(max(0, self.embedder.findData(s.embedder)))
        r.add(FormRow("Text embedder", self.embedder, "Changing it re-indexes the library"))
        self.weight = LabeledSlider(0, 1, s.dense_weight)
        r.add(FormRow("Keywords vs vectors", self.weight, "0 = BM25 only · 1 = vectors only"))
        self.top_k = QSpinBox()
        self.top_k.setRange(1, 20)
        self.top_k.setValue(s.top_k)
        r.add(FormRow("Results per question", self.top_k, "", 120))
        self.ocr = QCheckBox("Read text in photos (OCR)")
        self.ocr.setChecked(s.use_ocr)
        r.add(self.ocr)
        self.clip = QCheckBox("Use CLIP image embeddings when installed")
        self.clip.setChecked(s.use_clip)
        r.add(self.clip)
        self.whisper = QComboBox()
        for k in ("tiny", "base", "small", "medium"):
            self.whisper.addItem(k, k)
        self.whisper.setCurrentIndex(max(0, self.whisper.findData(s.whisper_model)))
        r.add(FormRow("Whisper model", self.whisper, "Bigger = more accurate, slower", 160))
        lay.addWidget(r)

        cap = Card("tonal", padding=20, spacing=8)
        cap.add(label("Local AI capabilities", "title"))
        caps = engine.capabilities()
        for key, (name, cmd) in CAPS.items():
            row = QHBoxLayout()
            row.addWidget(label(name), 1)
            row.addWidget(label(cmd, "code"))
            row.addWidget(Chip("installed" if caps[key] else "not installed", "success" if caps[key] else "chip"))
            cap.add(row)
        cap.add(label("All three are optional and run offline after a one-time model download "
                      "(RapidOCR ships its models inside the package).", "caption", wrap=True))
        lay.addWidget(cap)

        st = Card("true", padding=20, spacing=8)
        st.add(label("Storage", "title"))
        st.add(label(f"Index, thumbnails and settings: {engine.home}", "muted", wrap=True))
        row = QHBoxLayout()
        ob = button("Open data folder", "outlined", icon="folder")
        ob.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(engine.home))))
        row.addWidget(ob)
        cb = button("Clear index", "danger", icon="delete")
        cb.clicked.connect(self._clear)
        row.addWidget(cb)
        row.addStretch(1)
        st.add(row)
        lay.addWidget(st)
        about = Card("tonal", padding=18)
        about.add(label(f"OmniDesk {__version__}", "title"))
        about.add(label("Documents + photos + recordings in one private index, with a tool-calling agent on top. "
                        "MIT licensed - github.com/rrachitp/omnidesk", "muted", wrap=True))
        lay.addWidget(about)
        lay.addStretch(1)

    def _prov(self):
        k = self.provider.currentData()
        if not self.model.text() or self.model.text() in DEFAULT_MODELS.values():
            self.model.setText(DEFAULT_MODELS.get(k, ""))

    def current(self) -> Settings:
        d = asdict(self.engine.settings)
        d.update(provider=self.provider.currentData(), model=self.model.text().strip(),
                 base_url=self.base_url.text().strip(), api_key=self.api_key.text().strip(),
                 max_steps=self.steps.value(), embedder=self.embedder.currentData(),
                 dense_weight=self.weight.value(), top_k=self.top_k.value(), use_ocr=self.ocr.isChecked(),
                 use_clip=self.clip.isChecked(), whisper_model=self.whisper.currentData())
        return Settings(**d)

    def save(self):
        needs = self.engine.update_settings(self.current())
        self.saved.emit(needs)
        self.shell.toast("Saved." + (" Re-add your folders to re-index with the new options." if needs else ""),
                         "success")

    def test(self):
        s = self.current()
        chat = make_chat(s)
        if chat is None:
            self.test_chip.setText("offline - nothing to test")
            return
        self.test_chip.setText("testing…")

        def job(_w):
            return chat.chat("Reply with the word OK.", [{"role": "user", "content": "ping"}])["content"]

        def ok(text):
            self.test_chip.setText("connected")
            self.test_chip.set_kind("success")
            self.shell.toast(f"{chat.model} replied: {text[:60]}", "success")

        def bad(msg):
            self.test_chip.setText("failed")
            self.test_chip.set_kind("error")
            self.shell.toast(msg, "error", 6000)

        run_in_thread(job, on_result=ok, on_error=bad)

    def _clear(self):
        if QMessageBox.question(self, "Clear index", "Remove every file from the index?") == QMessageBox.Yes:
            self.engine.clear()
            self.saved.emit(False)
            self.shell.toast("Index cleared.")
