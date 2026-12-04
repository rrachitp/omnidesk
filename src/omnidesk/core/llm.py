"""Chat clients with native tool calling for Ollama, OpenAI(-compatible) and Anthropic.

Plain HTTP with ``httpx`` - no vendor SDKs. Every provider takes and returns
one neutral message format::

    {"role": "user" | "assistant" | "tool", "content": str,
     "tool_calls": [{"id": str, "name": str, "arguments": dict}],   # assistant
     "tool_call_id": str, "name": str}                               # tool
"""
from __future__ import annotations

import json
import os

import httpx

from ..config import Settings

PROVIDERS = {
    "offline": "Offline (no LLM - routed search + extractive answer)",
    "ollama": "Ollama (local, private)",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "openai_compat": "OpenAI-compatible (LM Studio, vLLM, Groq...)",
}
DEFAULT_MODELS = {"ollama": "qwen2.5:7b", "openai": "gpt-4o-mini", "anthropic": "claude-haiku-5-5",
                  "openai_compat": "local-model"}


class LLMError(RuntimeError):
    pass


class BaseChat:
    def __init__(self, s: Settings):
        self.s = s
        self.model = s.model or DEFAULT_MODELS.get(s.provider, "")
        self.timeout = httpx.Timeout(180.0, connect=10.0)

    def chat(self, system: str, messages: list[dict], tools: list[dict] | None = None) -> dict:  # pragma: no cover
        raise NotImplementedError

    def _post(self, url: str, body: dict, headers: dict | None = None) -> dict:
        try:
            r = httpx.post(url, json=body, headers=headers or {}, timeout=self.timeout)
        except httpx.HTTPError as e:
            raise LLMError(f"Could not reach {url}: {e}") from e
        if r.status_code >= 400:
            raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
        return r.json()


def _schema(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": t} for t in tools]


class OllamaChat(BaseChat):
    def chat(self, system, messages, tools=None):
        url = (self.s.base_url or "http://localhost:11434").rstrip("/") + "/api/chat"
        msgs = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                msgs.append({"role": "assistant", "content": m.get("content", ""),
                             "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                            for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                msgs.append({"role": "tool", "content": m["content"], "tool_name": m.get("name", "")})
            else:
                msgs.append({"role": m["role"], "content": m["content"]})
        body = {"model": self.model, "messages": msgs, "stream": False,
                "options": {"temperature": self.s.temperature}}
        if tools:
            body["tools"] = _schema(tools)
        msg = self._post(url, body).get("message", {})
        calls = [{"id": f"call_{i}", "name": c["function"]["name"],
                  "arguments": _args(c["function"].get("arguments"))} for i, c in enumerate(msg.get("tool_calls") or [])]
        return {"role": "assistant", "content": msg.get("content", ""), "tool_calls": calls}


class OpenAIChat(BaseChat):
    default_url = "https://api.openai.com/v1"

    def chat(self, system, messages, tools=None):
        base = (self.s.base_url or self.default_url).rstrip("/")
        key = self.s.api_key or os.environ.get("OPENAI_API_KEY", "")
        msgs = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                msgs.append({"role": "assistant", "content": m.get("content") or None,
                             "tool_calls": [{"id": c["id"], "type": "function",
                                             "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                                            for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                msgs.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                msgs.append({"role": m["role"], "content": m["content"]})
        body = {"model": self.model, "messages": msgs, "temperature": self.s.temperature}
        if tools:
            body["tools"] = _schema(tools)
        data = self._post(base + "/chat/completions", body, {"Authorization": f"Bearer {key}"} if key else {})
        msg = data["choices"][0]["message"]
        calls = [{"id": c["id"], "name": c["function"]["name"], "arguments": _args(c["function"].get("arguments"))}
                 for c in msg.get("tool_calls") or []]
        return {"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls}


class OpenAICompatChat(OpenAIChat):
    default_url = "http://localhost:1234/v1"


class AnthropicChat(BaseChat):
    def chat(self, system, messages, tools=None):
        base = (self.s.base_url or "https://api.anthropic.com").rstrip("/")
        key = self.s.api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        msgs: list[dict] = []
        for m in messages:
            if m["role"] == "assistant":
                blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
                blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["arguments"]}
                           for c in m.get("tool_calls") or []]
                msgs.append({"role": "assistant", "content": blocks})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if msgs and msgs[-1]["role"] == "user" and isinstance(msgs[-1]["content"], list):
                    msgs[-1]["content"].append(block)
                else:
                    msgs.append({"role": "user", "content": [block]})
            else:
                msgs.append({"role": "user", "content": m["content"]})
        body = {"model": self.model, "system": system, "messages": msgs, "max_tokens": 1024,
                "temperature": self.s.temperature}
        if tools:
            body["tools"] = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                             for t in tools]
        data = self._post(base + "/v1/messages", body, {"x-api-key": key, "anthropic-version": "2023-06-01"})
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        calls = [{"id": b["id"], "name": b["name"], "arguments": b.get("input") or {}}
                 for b in data.get("content", []) if b.get("type") == "tool_use"]
        return {"role": "assistant", "content": text, "tool_calls": calls}


def _args(a) -> dict:
    if isinstance(a, dict):
        return a
    try:
        return json.loads(a or "{}")
    except ValueError:
        return {}


def make_chat(s: Settings) -> BaseChat | None:
    return {"ollama": OllamaChat, "openai": OpenAIChat, "anthropic": AnthropicChat,
            "openai_compat": OpenAICompatChat}.get(s.provider, lambda _s: None)(s)
