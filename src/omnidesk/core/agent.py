"""The assistant: answers questions across documents, photos and recordings.

Two modes share the same tools and produce the same :class:`Answer`:

* **Offline** - a keyword router picks the likely modality, the hybrid index
  is searched (routed + unfiltered, merged) and an extractive answer is
  composed from the best sentences, each with a citation.
* **LLM agent** - a tool-calling loop (Ollama / OpenAI / Anthropic). The model
  decides what to search, in which modality, and can open a source; its final
  answer cites sources as [n]. If the model fails, the offline answer is
  returned instead of an error.
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .audio import fmt_time
from .llm import LLMError, make_chat
from .models import Hit
from .text import best_sentences, terms, tokenize

ROUTES: dict[str, set[str]] = {
    "image": {"photo", "photos", "picture", "pictures", "image", "images", "screenshot", "screenshots", "pic",
              "pics", "poster", "flyer", "whiteboard", "scan", "scanned", "selfie", "camera", "snapshot",
              "receipt", "receipts", "sign", "colour", "color", "drawing", "diagram"},
    "audio": {"said", "say", "says", "saying", "mention", "mentioned", "meeting", "meetings", "call", "calls",
              "recording", "recordings", "voice", "memo", "podcast", "discussed", "discuss", "talked", "talk",
              "transcript", "spoke", "asked", "promised", "agreed", "standup", "interview", "conversation"},
    "document": {"document", "documents", "doc", "docs", "pdf", "contract", "policy", "handbook", "report",
                 "agreement", "manual", "lease", "clause", "section", "spec", "guide", "recipe", "notes"},
}

SYSTEM = """You are OmniDesk, a private assistant for the user's own files: documents, photos (searchable by \
OCR text, captions, colours and CLIP) and recordings (transcripts with timestamps and speakers).
Use the tools to find evidence before answering. Search the right modality when the question implies one \
("in the meeting" -> audio, "the photo/receipt/whiteboard" -> image), otherwise search "any".
Answer concisely and cite every fact with the source number in square brackets, e.g. [2]. \
If the library does not contain the answer, say so. Never invent sources."""

TOOLS = [
    {"name": "search", "description": "Search the user's library. Returns numbered sources.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string", "description": "What to look for"},
         "modality": {"type": "string", "enum": ["any", "document", "image", "audio"],
                      "description": "Restrict to one kind of file"},
         "k": {"type": "integer", "description": "Number of results (1-8)"}},
         "required": ["query"]}},
    {"name": "open_source", "description": "Read the full text of a numbered source returned by search.",
     "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}},
    {"name": "list_library", "description": "List files in the library, optionally of one modality.",
     "parameters": {"type": "object", "properties": {
         "modality": {"type": "string", "enum": ["any", "document", "image", "audio"]}}}},
]


@dataclass
class Step:
    kind: str           # route | search | open | list | llm | fallback
    title: str
    detail: str = ""
    ms: int = 0


@dataclass
class Answer:
    text: str
    sources: list[Hit]
    steps: list[Step] = field(default_factory=list)
    mode: str = "offline"
    route: str = "any"
    latency_ms: int = 0
    error: str = ""


def route(question: str) -> str:
    """Guess the modality a question is about ('any' when unclear)."""
    words = set(tokenize(question))
    scores = {m: len(words & kw) for m, kw in ROUTES.items()}
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return "any"
    ranked = sorted(scores.values(), reverse=True)
    return best if ranked[0] > ranked[1] else "any"


def image_snippet(h: Hit, question: str, n: int = 5) -> str:
    """Caption and the OCR lines that best match the question, in reading order."""
    caption = h.item.meta.get("caption", "")
    lines = [x.strip() for x in (h.item.meta.get("ocr") or "").splitlines() if x.strip()]
    q = set(terms(question))
    ranked = sorted(range(len(lines)), key=lambda i: (-len(q & set(terms(lines[i]))), i))[:n]
    picked = " / ".join(lines[i] for i in sorted(ranked))
    colours = ", ".join(c for c, _ in h.item.meta.get("colors", [])[:2])
    parts = [p for p in (caption, f"text: {picked}" if picked else "") if p]
    return "; ".join(parts) if parts else f"a mostly {colours} picture"


def source_line(n: int, h: Hit, chars: int = 280) -> str:
    snippet = re.sub(r"\s+", " ", h.chunk.text)[:chars]
    return f"[{n}] {h.item.modality} · {h.label}: {snippet}"


class Assistant:
    def __init__(self, engine):
        self.engine = engine

    # ------------------------------------------------------------------ shared search
    def _search(self, query: str, modality: str, k: int, registry: list[Hit]) -> list[tuple[int, Hit]]:
        hits = self.engine.search(query, k=k, modality=None if modality in ("", "any") else modality)
        out = []
        for h in hits:
            idx = next((i for i, r in enumerate(registry) if r.chunk.id == h.chunk.id), None)
            if idx is None:
                registry.append(h)
                idx = len(registry) - 1
            out.append((idx + 1, h))
        return out

    def retrieve(self, question: str, k: int, modality: str | None = None) -> tuple[str, list[Hit], list[Step]]:
        """Routed + unfiltered search, merged (routed results first). ``modality`` forces a filter."""
        steps: list[Step] = []
        registry: list[Hit] = []
        t = time.perf_counter()
        if modality and modality != "any":
            r = modality
            steps.append(Step("route", f"Filter → {r}", "chosen by you"))
            self._search(question, r, k, registry)
            steps.append(Step("search", f"search(\"{question[:60]}\", {r})", f"{len(registry)} results",
                              int((time.perf_counter() - t) * 1000)))
            return r, registry[:k], steps
        r = route(question)
        steps.append(Step("route", f"Route → {r}", "keyword router over the question"))
        if r != "any":
            self._search(question, r, k, registry)
        self._search(question, "any", k, registry)
        hits = registry[:k] if r == "any" else (
            [h for h in registry if h.item.modality == r][: max(2, k // 2)] +
            [h for h in registry if h.item.modality != r])[:k]
        steps.append(Step("search", f"search(\"{question[:60]}\", {r})", f"{len(hits)} results",
                          int((time.perf_counter() - t) * 1000)))
        return r, hits, steps

    # ------------------------------------------------------------------ offline
    def answer_offline(self, question: str, k: int | None = None, modality: str | None = None) -> Answer:
        t0 = time.perf_counter()
        k = k or self.engine.settings.top_k
        r, hits, steps = self.retrieve(question, k, modality)
        if not hits:
            return Answer("I couldn't find anything about that in your library.", [], steps, "offline", r,
                          int((time.perf_counter() - t0) * 1000))
        lines = ["Here's what I found in your library:"]
        # only quote extra sources that share words with the question when the best one does
        keyword_hit = "keywords" in hits[0].why
        quoted = [h for i, h in enumerate(hits) if i == 0 or not keyword_hit or "keywords" in h.why][:3]
        for h in quoted:
            n = hits.index(h) + 1
            body = image_snippet(h, question) if h.item.modality == "image" else best_sentences(h.chunk.text,
                                                                                                  question, 2)
            lead = {"image": "Photo", "audio": "Recording", "document": "Document"}[h.item.modality]
            where = f" at {fmt_time(h.chunk.start)}" if h.chunk.start is not None else ""
            body = re.sub(r"\s+", " ", body).strip()
            lines.append(f"• {lead} “{h.item.title}”{where}: {body} [{n}]")
        return Answer("\n".join(lines), hits, steps, "offline", r, int((time.perf_counter() - t0) * 1000))

    # ------------------------------------------------------------------ LLM agent
    def answer(self, question: str, on_step: Callable[[Step], None] | None = None, stop=None,
               modality: str | None = None) -> Answer:
        s = self.engine.settings
        chat = make_chat(s)
        if chat is None:
            a = self.answer_offline(question, modality=modality)
            for st in a.steps:
                on_step and on_step(st)
            return a
        t0 = time.perf_counter()
        steps: list[Step] = []
        registry: list[Hit] = []

        def emit(st: Step):
            steps.append(st)
            if on_step:
                on_step(st)

        note = f"\n\n(Only search {modality} files.)" if modality and modality != "any" else ""
        messages: list[dict] = [{"role": "user", "content": question + note}]
        final = ""
        try:
            for i in range(s.max_steps + 1):
                if stop is not None and stop.is_set():
                    break
                tl = time.perf_counter()
                msg = chat.chat(SYSTEM, messages, TOOLS if i < s.max_steps else None)
                emit(Step("llm", f"{chat.model}: " + ("tool calls" if msg["tool_calls"] else "final answer"),
                          (msg["content"] or "")[:200], int((time.perf_counter() - tl) * 1000)))
                messages.append(msg)
                if not msg["tool_calls"]:
                    final = msg["content"]
                    break
                for call in msg["tool_calls"]:
                    result = self._run_tool(call["name"], call["arguments"], registry, emit)
                    messages.append({"role": "tool", "tool_call_id": call["id"], "name": call["name"],
                                     "content": result})
        except LLMError as e:
            fb = self.answer_offline(question, modality=modality)
            fb.steps = steps + [Step("fallback", "LLM unavailable - offline answer", str(e)[:200])] + fb.steps
            fb.error = str(e)
            fb.latency_ms = int((time.perf_counter() - t0) * 1000)
            return fb
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", final) if 0 < int(n) <= len(registry)})
        # renumber so citations are 1..m in order of the sources panel
        mapping = {old: new for new, old in enumerate(cited, 1)}
        text = re.sub(r"\[(\d+)\]", lambda m: f"[{mapping[int(m.group(1))]}]" if int(m.group(1)) in mapping
                      else "", final).strip()
        sources = [registry[n - 1] for n in cited] or registry[:3]
        return Answer(text or "(the model returned an empty answer)", sources, steps, s.provider, route(question),
                      int((time.perf_counter() - t0) * 1000))

    def _run_tool(self, name: str, args: dict, registry: list[Hit], emit) -> str:
        t = time.perf_counter()
        if name == "search":
            q = str(args.get("query", "")).strip()
            mod = str(args.get("modality", "any") or "any")
            k = max(1, min(8, int(args.get("k", 5) or 5)))
            res = self._search(q, mod, k, registry)
            out = "\n".join(source_line(n, h) for n, h in res) or "No results."
            emit(Step("search", f"search(\"{q[:60]}\", {mod})", f"{len(res)} results",
                      int((time.perf_counter() - t) * 1000)))
            return out
        if name == "open_source":
            n = int(args.get("n", 0) or 0)
            if not 0 < n <= len(registry):
                return f"No source [{n}]."
            h = registry[n - 1]
            full = self.engine.item_text(h.item.id)
            emit(Step("open", f"open_source({n})", h.label, int((time.perf_counter() - t) * 1000)))
            return f"[{n}] {h.item.title}\n{full[:4000]}"
        if name == "list_library":
            mod = args.get("modality") or "any"
            items = [i for i in self.engine.index.items.values() if mod == "any" or i.modality == mod]
            emit(Step("list", f"list_library({mod})", f"{len(items)} files"))
            return "\n".join(f"- {i.modality}: {i.title} ({i.meta.get('date', '')})" for i in items[:60]) or "Empty."
        return f"Unknown tool {name}."
