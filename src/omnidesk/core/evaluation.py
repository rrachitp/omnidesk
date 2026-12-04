"""Evaluation harness: retrieval quality, routing accuracy and answer keywords, per modality."""
from __future__ import annotations

import copy
import json
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .agent import route

MODS = ("document", "image", "audio")


@dataclass
class Case:
    question: str
    modality: str
    sources: list[str]
    keywords: list[str] = field(default_factory=list)


@dataclass
class CaseResult:
    question: str
    modality: str
    routed: str
    hit: bool
    rr: float
    keyword_recall: float      # expected keywords present in the offline answer
    context_recall: float      # expected keywords present anywhere in the top-k retrieved text
    ms: int
    top: list[str]


@dataclass
class EvalReport:
    k: int
    results: list[CaseResult]
    aggregate: dict
    per_modality: dict
    routing: dict              # expected -> {predicted: count}

    def to_json(self) -> str:
        return json.dumps({"k": self.k, "aggregate": self.aggregate, "per_modality": self.per_modality,
                           "routing": self.routing, "results": [asdict(r) for r in self.results]}, indent=2)

    def to_markdown(self) -> str:
        a = self.aggregate
        lines = [f"# OmniDesk evaluation ({len(self.results)} questions, k={self.k})", "",
                 "| Slice | n | Hit@k | MRR | Routed to modality | Misrouted | Answer keyword recall | "
                 "Context recall |",
                 "|---|---|---|---|---|---|---|---|",
                 f"| **all** | {a['n']} | {a['hit']:.3f} | {a['mrr']:.3f} | {a['routing']:.3f} | {a['misrouted']} | "
                 f"{a['keyword_recall']:.3f} | {a['context_recall']:.3f} |"]
        for m, v in self.per_modality.items():
            lines.append(f"| {m} | {v['n']} | {v['hit']:.3f} | {v['mrr']:.3f} | {v['routing']:.3f} | {v['misrouted']} | "
                         f"{v['keyword_recall']:.3f} | {v['context_recall']:.3f} |")
        lines += ["", f"Mean latency (offline answer): {a['ms']:.1f} ms"]
        return "\n".join(lines)


def load_cases(path: str | Path) -> list[Case]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(Case(d["question"], d.get("modality", "any"), d.get("sources", []), d.get("keywords", [])))
    return out


def _agg(rs: list[CaseResult]) -> dict:
    n = len(rs) or 1
    return {"n": len(rs), "hit": sum(r.hit for r in rs) / n, "mrr": sum(r.rr for r in rs) / n,
            "routing": sum(r.routed == r.modality for r in rs) / n,
            # of the questions the router committed to a modality, how many it got right
            "routing_precision": (sum(r.routed == r.modality for r in rs) /
                                  max(1, sum(r.routed != "any" for r in rs))),
            "misrouted": sum(r.routed not in ("any", r.modality) for r in rs),
            "keyword_recall": sum(r.keyword_recall for r in rs) / n,
            "context_recall": sum(r.context_recall for r in rs) / n, "ms": sum(r.ms for r in rs) / n}


def _kw(keywords: list[str], text: str) -> float:
    if not keywords:
        return 1.0
    t = text.lower()
    return sum(k.lower() in t for k in keywords) / len(keywords)


def run_eval(engine, cases: list[Case], k: int | None = None, progress: Callable[[int, int, str], None] | None = None,
             stop=None) -> EvalReport:
    k = k or engine.settings.top_k
    results = []
    for i, c in enumerate(cases):
        if stop is not None and stop.is_set():
            break
        if progress:
            progress(i, len(cases), c.question)
        t = time.perf_counter()
        ans = engine.assistant.answer_offline(c.question, k)
        ms = int((time.perf_counter() - t) * 1000)
        names = [Path(h.item.path).name for h in ans.sources]
        rank = next((j + 1 for j, nm in enumerate(names) if nm in c.sources), None)
        ctx = " ".join(h.chunk.text for h in ans.sources)
        results.append(CaseResult(c.question, c.modality, route(c.question), rank is not None and rank <= k,
                                  1.0 / rank if rank else 0.0, _kw(c.keywords, ans.text), _kw(c.keywords, ctx), ms,
                                  names[:k]))
    if progress:
        progress(len(cases), len(cases), "done")
    routing: dict = {}
    for r in results:
        routing.setdefault(r.modality, {}).setdefault(r.routed, 0)
        routing[r.modality][r.routed] += 1
    per = {m: _agg([r for r in results if r.modality == m]) for m in MODS if any(r.modality == m for r in results)}
    return EvalReport(k, results, _agg(results), per, routing)


def retriever_ablation(engine, cases: list[Case], k: int | None = None) -> dict:
    """Hit@k / MRR for keyword-only, vector-only and hybrid retrieval on the current index."""
    out = {}
    saved = engine.settings.dense_weight
    try:
        for name, w in (("BM25 only", 0.0), ("Vectors only", 1.0), ("Hybrid (RRF)", 0.5)):
            engine.settings.dense_weight = w
            rep = run_eval(engine, cases, k)
            out[name] = {"hit": rep.aggregate["hit"], "mrr": rep.aggregate["mrr"],
                         **{f"hit_{m}": v["hit"] for m, v in rep.per_modality.items()}}
    finally:
        engine.settings.dense_weight = saved
    return out


def ocr_ablation(engine, cases: list[Case], library: list[str | Path], k: int | None = None) -> dict:
    """Re-index the library in a temporary folder with OCR off vs on and compare image questions."""
    from .engine import OmniEngine

    out = {}
    for name, use in (("without OCR", False), ("with OCR", True)):
        s = copy.deepcopy(engine.settings)
        s.use_ocr = use
        with tempfile.TemporaryDirectory() as tmp:
            e = OmniEngine(s, tmp)
            e.ingest(library)
            rep = run_eval(e, cases, k)
            img = rep.per_modality.get("image", {})
            out[name] = {"hit": rep.aggregate["hit"], "image_hit": img.get("hit", 0.0),
                         "image_keyword_recall": img.get("keyword_recall", 0.0)}
    return out
