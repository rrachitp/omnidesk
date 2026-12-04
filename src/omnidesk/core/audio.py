"""Audio: local speech-to-text and transcript files.

* Audio files (``.wav .mp3 .m4a .flac .ogg``) are transcribed on your machine
  with `faster-whisper` (optional: ``pip install faster-whisper``), with
  segment timestamps.
* Transcript files (``.vtt`` / ``.srt``, e.g. exported from Teams, Zoom or
  YouTube) are imported directly, keeping timestamps and speaker names.
* If an audio file has a transcript next to it (``call.mp3`` + ``call.vtt``)
  the transcript is used and no model is needed.

Segments are grouped into ~45-second windows for retrieval, so a search hit
points to a time range you can jump to.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac"}
TRANSCRIPT_EXTS = {".vtt", ".srt"}

_TS = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: str = ""


def _secs(m: re.Match) -> float:
    h, mnt, s, ms = m.groups()
    return int(h or 0) * 3600 + int(mnt) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def fmt_time(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def parse_transcript(text: str) -> list[Segment]:
    """Parse WebVTT or SRT. Speakers from ``<v Name>`` tags or ``Name: text`` prefixes."""
    segs: list[Segment] = []
    blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n").strip())
    for b in blocks:
        lines = [x for x in b.split("\n") if x.strip()]
        ts_i = next((i for i, x in enumerate(lines) if "-->" in x), None)
        if ts_i is None:
            continue
        times = list(_TS.finditer(lines[ts_i]))
        if len(times) < 2:
            continue
        body = " ".join(lines[ts_i + 1:]).strip()
        speaker = ""
        m = re.match(r"<v\s+([^>]+)>(.*)", body)
        if m:
            speaker, body = m.group(1).strip(), m.group(2)
        else:
            m = re.match(r"([A-Z][\w .'-]{0,30}):\s+(.*)", body)
            if m:
                speaker, body = m.group(1).strip(), m.group(2)
        body = re.sub(r"</?[^>]+>", "", body).strip()
        if body:
            segs.append(Segment(_secs(times[0]), _secs(times[1]), body, speaker))
    return segs


@lru_cache(maxsize=2)
def _whisper(model_size: str):
    from faster_whisper import WhisperModel  # optional dependency

    return WhisperModel(model_size, device="auto", compute_type="int8")


def whisper_available() -> bool:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    return True


def transcribe(path: Path, model_size: str = "base") -> tuple[list[Segment], dict]:
    """Speech-to-text with faster-whisper. Returns segments and info (language, duration)."""
    if not whisper_available():
        raise RuntimeError("Transcribing audio needs: pip install faster-whisper "
                           "(or put a .vtt/.srt transcript next to the audio file).")
    segments, info = _whisper(model_size).transcribe(str(path), vad_filter=True)
    segs = [Segment(s.start, s.end, s.text.strip()) for s in segments]
    return segs, {"language": info.language, "duration": round(info.duration, 1), "engine": f"whisper-{model_size}"}


def sidecar_transcript(path: Path) -> Path | None:
    for ext in (".vtt", ".srt"):
        p = path.with_suffix(ext)
        if p.exists():
            return p
    return None


def load_segments(path: Path, model_size: str = "base") -> tuple[list[Segment], dict]:
    ext = path.suffix.lower()
    if ext in TRANSCRIPT_EXTS:
        segs = parse_transcript(path.read_text(encoding="utf-8", errors="ignore"))
        return segs, {"engine": "transcript file", "duration": round(segs[-1].end, 1) if segs else 0}
    side = sidecar_transcript(path)
    if side:
        segs = parse_transcript(side.read_text(encoding="utf-8", errors="ignore"))
        return segs, {"engine": f"sidecar {side.suffix}", "duration": round(segs[-1].end, 1) if segs else 0}
    return transcribe(path, model_size)


def windows(segs: list[Segment], seconds: float = 45.0) -> list[tuple[float, float, str, list[str]]]:
    """Group segments into ~``seconds`` windows: (start, end, text with speaker labels, speakers)."""
    out = []
    cur: list[Segment] = []
    for s in segs:
        if cur and s.end - cur[0].start > seconds:
            out.append(cur)
            cur = []
        cur.append(s)
    if cur:
        out.append(cur)
    res = []
    for w in out:
        lines, last = [], None
        for s in w:
            if s.speaker and s.speaker != last:
                lines.append(f"{s.speaker}: {s.text}")
                last = s.speaker
            else:
                lines.append(s.text)
        res.append((w[0].start, w[-1].end, " ".join(lines), sorted({s.speaker for s in w if s.speaker})))
    return res
