"""Settings and the app data folder."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path


def app_home() -> Path:
    """%APPDATA%\\OmniDesk on Windows, ~/.omnidesk elsewhere (override: OMNIDESK_HOME)."""
    if os.environ.get("OMNIDESK_HOME"):
        p = Path(os.environ["OMNIDESK_HOME"])
    elif sys.platform == "win32" and os.environ.get("APPDATA"):
        p = Path(os.environ["APPDATA"]) / "OmniDesk"
    else:
        p = Path.home() / ".omnidesk"
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass
class Settings:
    provider: str = "offline"           # offline | ollama | openai | anthropic | openai_compat
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    temperature: float = 0.2
    max_steps: int = 4                  # agent tool-call rounds
    embedder: str = "hashing"           # hashing | fastembed | ollama | auto
    use_ocr: bool = True
    use_clip: bool = True               # only if fastembed is installed
    whisper_model: str = "base"         # tiny | base | small | medium
    chunk_size: int = 700
    top_k: int = 6
    dense_weight: float = 0.5           # 0 = BM25 only, 1 = vectors only

    @classmethod
    def load(cls, path: Path) -> Settings:
        if path.exists():
            try:
                d = json.loads(path.read_text(encoding="utf-8"))
                names = {f.name for f in fields(cls)}
                return cls(**{k: v for k, v in d.items() if k in names})
            except (ValueError, TypeError):
                pass
        return cls()

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
