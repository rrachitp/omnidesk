"""Document loading: PDF, Word, Markdown, HTML and plain text -> pages of text."""
from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from pathlib import Path

TEXT_EXTS = {".txt", ".md", ".markdown", ".rst", ".csv", ".json", ".log", ".ini", ".toml", ".yaml", ".yml"}
DOC_EXTS = TEXT_EXTS | {".pdf", ".docx", ".html", ".htm"}


class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in ("p", "br", "div", "li", "h1", "h2", "h3", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def clean(text: str) -> str:
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"-\n(\w)", r"\1", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_pages(path: str | Path) -> list[tuple[int, str]]:
    """Return ``[(page_number, text), ...]`` (page 1 for formats without pages)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(p))
        return [(i + 1, clean(pg.extract_text() or "")) for i, pg in enumerate(reader.pages)]
    if ext == ".docx":
        try:
            import docx  # python-docx
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("Word support needs: pip install python-docx") from e
        d = docx.Document(str(p))
        return [(1, clean("\n".join(par.text for par in d.paragraphs)))]
    raw = p.read_text(encoding="utf-8", errors="ignore")
    if ext in (".html", ".htm"):
        parser = _HTMLText()
        parser.feed(raw)
        raw = html.unescape("".join(parser.parts))
    return [(1, clean(raw))]


def title_of(path: Path, first_page: str) -> str:
    for line in first_page.splitlines()[:5]:
        s = line.strip().lstrip("#").strip()
        if 3 <= len(s) <= 90:
            return s
    return path.stem.replace("_", " ").replace("-", " ")
