import json

import pytest

from omnidesk.core import llm as llm_mod
from omnidesk.core.agent import route
from omnidesk.core.evaluation import load_cases, run_eval


def test_ingest_all_modalities(engine):
    st = engine.stats()
    assert st["document"] == 4 and st["image"] == 7 and st["audio"] == 3
    rep = engine.ingest([engine.items()[0].path])
    assert rep.skipped and not rep.added  # unchanged files are skipped


def test_ocr_reads_text_in_photos(engine):
    pytest.importorskip("rapidocr_onnxruntime")
    wifi = next(i for i in engine.items("image") if "IMG_2102" in i.path)
    assert "crumb2026" in wifi.meta["ocr"]


def test_search_filters_by_modality(engine):
    hits = engine.search("flour", k=10, modality="audio")
    assert hits and all(h.item.modality == "audio" for h in hits)
    assert engine.search("Christmas opening hours", k=3)[0].item.modality == "audio"


def test_router():
    assert route("what did Raj say on the call") == "audio"
    assert route("find the photo of the receipt") == "image"
    assert route("what does the lease agreement say") == "document"
    assert route("how much is rent") == "any"


def test_offline_answer_has_citations(engine):
    a = engine.ask("How many paid holiday days do full-time staff get?")
    assert a.mode == "offline" and "[1]" in a.text and "20" in a.text
    assert a.sources[0].item.path.endswith("staff_handbook.md")


class FakeChat:
    """Scripted tool-calling model: search first, then answer citing source 1."""

    model = "fake"

    def __init__(self, s):
        self.calls = 0

    def chat(self, system, messages, tools=None):
        self.calls += 1
        if self.calls == 1:
            return {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "name": "search", "arguments": {"query": "guest wifi password", "modality": "image"}}]}
        tool_msg = messages[-1]["content"]
        assert tool_msg.startswith("[1]") and "crumb2026" in tool_msg
        return {"role": "assistant", "content": "The password is crumb2026 [1].", "tool_calls": []}


def test_llm_agent_loop_with_tools(engine, monkeypatch):
    monkeypatch.setattr("omnidesk.core.agent.make_chat", lambda s: FakeChat(s))
    a = engine.ask("wifi?")
    assert a.text == "The password is crumb2026 [1]." and a.sources[0].item.modality == "image"
    kinds = [s.kind for s in a.steps]
    assert kinds[:3] == ["llm", "search", "llm"]


def test_llm_failure_falls_back_to_offline(engine, monkeypatch):
    class Broken:
        model = "x"

        def chat(self, *a, **k):
            raise llm_mod.LLMError("connection refused")

    monkeypatch.setattr("omnidesk.core.agent.make_chat", lambda s: Broken())
    a = engine.ask("What is the monthly rent for the shop?")
    assert a.error and "2,850" in a.text and any(s.kind == "fallback" for s in a.steps)


class _Resp:
    def __init__(self, data):
        self.status_code = 200
        self._d = data
        self.text = json.dumps(data)

    def json(self):
        return self._d


@pytest.mark.parametrize("provider,reply", [
    ("ollama", {"message": {"content": "", "tool_calls": [{"function": {"name": "search",
                                                                      "arguments": {"query": "x"}}}]}}),
    ("openai", {"choices": [{"message": {"content": None, "tool_calls": [
        {"id": "t1", "function": {"name": "search", "arguments": "{\"query\": \"x\"}"}}]}}]}),
    ("anthropic", {"content": [{"type": "text", "text": "hm"},
                               {"type": "tool_use", "id": "t1", "name": "search", "input": {"query": "x"}}]}),
])
def test_providers_parse_tool_calls(provider, reply, monkeypatch):
    from omnidesk.config import Settings

    sent = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        sent["url"], sent["body"] = url, json
        return _Resp(reply)

    monkeypatch.setattr(llm_mod.httpx, "post", fake_post)
    chat = llm_mod.make_chat(Settings(provider=provider, api_key="k"))
    history = [{"role": "user", "content": "hi"},
               {"role": "assistant", "content": "", "tool_calls": [{"id": "t0", "name": "search",
                                                                     "arguments": {"query": "a"}}]},
               {"role": "tool", "tool_call_id": "t0", "name": "search", "content": "[1] result"}]
    out = chat.chat("sys", history, [{"name": "search", "description": "d", "parameters": {"type": "object"}}])
    assert out["tool_calls"][0]["name"] == "search" and out["tool_calls"][0]["arguments"] == {"query": "x"}
    assert "tools" in sent["body"]


def test_eval_harness_on_sample(engine, eval_file):
    rep = run_eval(engine, load_cases(eval_file))
    assert rep.aggregate["n"] == 26
    assert rep.aggregate["hit"] >= 0.9 and rep.aggregate["misrouted"] == 0
    assert set(rep.per_modality) == {"document", "image", "audio"}
    assert "| **all** |" in rep.to_markdown()
