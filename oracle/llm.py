"""One small client for every free or local LLM, built to live inside tight token limits.

Providers, tried in this order (``ORACLE_LLM_PROVIDER`` forces one):

  custom   ORACLE_LLM_BASE + ORACLE_LLM_MODEL [+ ORACLE_LLM_KEY]: any OpenAI-compatible server
  groq     GROQ_API_KEY; free tier is ~8,000 tokens a minute *per model*, so Oracle rotates
           models, sizes each request to fit, and waits exactly as long as it is told to
  ollama   a local Ollama with a tool-calling model: free, private, no limits

Why this exists: the free tier counts prompt + reserved output against 8,000 tokens a
minute. The first agent sent 17 tool schemas and reserved 8,000 output tokens every turn,
so one question could never fit, and most ended in "error".
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

from .config import USER_AGENT
from .llm_groq import GROQ_BASE, GROQ_MODEL, PREFERENCE, to_openai_tools

OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
if not OLLAMA.startswith("http"):
    OLLAMA = "http://" + OLLAMA
# Local models known to call tools well, best first; the first installed one is used.
LOCAL = (
    "gpt-oss:120b",
    "qwen3.5",
    "qwen3.6",
    "gpt-oss",
    "qwen3",
    "glm",
    "mistral-small",
    "devstral",
    "llama3.3",
    "gemma4",
    "llama3.1",
    "granite",
    "qwen2.5",
)


class LLMError(RuntimeError):
    """The model can't answer (now). ``kind``: auth | limit | size | network | other."""

    def __init__(self, msg: str, kind: str = "other") -> None:
        super().__init__(msg)
        self.kind = kind


@dataclass
class Reply:
    text: str
    calls: list[dict]
    model: str
    raw: dict = field(default_factory=dict)


@dataclass
class Provider:
    name: str
    base: str
    key: str
    models: list[str]
    budget: int = 7600  # tokens (prompt + reserved output) allowed in one request
    out: int = 1400
    extra: dict = field(default_factory=dict)
    cooling: dict[str, float] = field(default_factory=dict)  # model -> usable again at
    sleep: Callable[[float], None] = time.sleep

    @property
    def label(self) -> str:
        return f"{self.name}:{self.models[0]}"

    def ready(self) -> str | None:
        t = time.time()
        return next((m for m in self.models if self.cooling.get(m, 0) <= t), None)

    def chat(
        self, messages: list[dict], tools: list[dict] | None = None, max_tokens: int | None = None, patience: float = 75
    ) -> Reply:
        """One turn. Rotates models on rate limits, shrinks on "too large", waits at most ``patience`` s."""
        end = time.time() + patience
        max_tokens = max_tokens or self.out
        msgs, shrink = messages, 0
        last: LLMError | None = None
        while True:
            m = self.ready()
            if m is None:
                wait = min(self.cooling[x] for x in self.models) - time.time()
                if time.time() + wait > end:
                    raise last or LLMError("rate limited", "limit")
                self.sleep(max(wait, 0.2))
                continue
            body = {
                "model": m,
                "messages": fit(msgs, tools, self.budget - max_tokens),
                "max_tokens": max_tokens,
                "temperature": 0.2,
                **self.extra,
            }
            if "gpt-oss" in m:
                body["reasoning_effort"] = "low"  # hidden reasoning is billed against the same limit
            if tools:
                body.update(tools=tools, tool_choice="auto")
            try:
                r = httpx.post(self.base + "/chat/completions", json=body, headers=self._headers(), timeout=180)
            except httpx.HTTPError as exc:
                raise LLMError(f"cannot reach {self.name}: {type(exc).__name__}", "network") from exc
            if r.status_code < 400:
                return self._parse(r.json(), m)
            msg = _message(r)
            if r.status_code in (401, 403):
                raise LLMError(f"{self.name} rejected the key", "auth")
            if r.status_code == 413 or "too large" in msg.lower() or "context length" in msg.lower():
                shrink += 1
                last = LLMError(f"{self.name}: request too large", "size")
                if shrink > 3:
                    raise last
                self.budget = int(self.budget * 0.7)
                max_tokens = max(600, int(max_tokens * 0.8))
                continue
            if r.status_code == 429:
                self.cooling[m] = time.time() + retry_after(r, msg)
                last = LLMError(f"{self.name} rate limit ({m}): {msg[:140]}", "limit")
                continue
            if r.status_code == 404 or "decommissioned" in msg or "does not exist" in msg:
                self.cooling[m] = time.time() + 86400
                last = LLMError(f"{self.name}: model {m} is gone", "other")
                if self.ready() is None and all(self.cooling.get(x, 0) > time.time() + 3600 for x in self.models):
                    raise last
                continue
            if r.status_code == 400 and "tool" in msg.lower() and shrink < 2:
                shrink += 1  # the model wrote a malformed call; a second try usually works
                continue
            if r.status_code >= 500 and shrink < 3:
                shrink += 1
                self.sleep(1.5 * shrink)
                continue
            raise LLMError(f"{self.name} error {r.status_code}: {msg[:200]}")

    def _headers(self) -> dict:
        h = {"User-Agent": USER_AGENT, "Content-Type": "application/json"}
        return {**h, "Authorization": f"Bearer {self.key}"} if self.key else h

    def _parse(self, d: dict, model: str) -> Reply:
        try:
            msg = d["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"{self.name}: malformed reply") from exc
        text = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S).strip()
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            a = fn.get("arguments")
            try:
                args = a if isinstance(a, dict) else json.loads(a or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(
                {"id": tc.get("id") or f"call_{i}", "name": fn.get("name", ""), "args": args if isinstance(args, dict) else {}}
            )
        return Reply(text, calls, model, d.get("usage") or {})


def _message(r: httpx.Response) -> str:
    try:
        e = r.json().get("error")
        return e.get("message", "") if isinstance(e, dict) else str(e)
    except (ValueError, AttributeError):
        return r.text[:300]


def retry_after(r: httpx.Response, msg: str = "") -> float:
    """Seconds until a 429 clears: header first, then "try again in 1m7.66s", else a guess."""
    try:
        return max(float(r.headers["retry-after"]), 0.5)
    except (KeyError, ValueError):
        pass
    m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)s)?(?:([\d.]+)ms)?", msg)
    if m and any(m.groups()):
        h, mi, s, ms = (float(x or 0) for x in m.groups())
        return h * 3600 + mi * 60 + s + ms / 1000 + 0.3
    return 20.0


# --------------------------------------------------------------------------- budgets


def tokens(x: object) -> int:
    """Upper-ish estimate without a tokenizer: JSON and coordinates run ~3.2 characters a token."""
    return int(len(x if isinstance(x, str) else json.dumps(x, separators=(",", ":"), default=str)) / 3.2) + 4


def fit(messages: list[dict], tools: list[dict] | None, budget: int) -> list[dict]:
    """Trim old tool results first, then newer ones, until the request fits ``budget`` tokens."""
    room = budget - (tokens(tools) if tools else 0)
    msgs = [dict(m) for m in messages]
    total = lambda: sum(tokens(m) for m in msgs)  # noqa: E731
    results = [i for i, m in enumerate(msgs) if m["role"] == "tool"]
    for cap in (1600, 700, 260):
        for i in results if cap == 260 else results[:-1]:
            if total() <= room:
                return msgs
            c = msgs[i]["content"]
            if len(c) > cap:
                msgs[i]["content"] = c[:cap] + " ...(trimmed)"
    if total() > room:  # last resort: the biggest remaining text loses its tail
        i = max(range(len(msgs)), key=lambda k: len(msgs[k].get("content") or ""))
        over = (total() - room) * 3.2
        c = msgs[i].get("content") or ""
        msgs[i]["content"] = c[: max(int(len(c) - over), 400)] + " ...(trimmed)"
    return msgs


# --------------------------------------------------------------------------- discovery


def providers() -> list[Provider]:
    want = os.environ.get("ORACLE_LLM_PROVIDER", "auto").lower()
    out = []
    base = os.environ.get("ORACLE_LLM_BASE", "").rstrip("/")
    if base and want in ("auto", "custom"):
        size = int(os.environ.get("ORACLE_LLM_CONTEXT", "24000"))
        out.append(
            Provider(
                "custom", base, os.environ.get("ORACLE_LLM_KEY", ""), [os.environ.get("ORACLE_LLM_MODEL", "default")], size, 2000
            )
        )
    if os.environ.get("GROQ_API_KEY") and want in ("auto", "groq"):
        size = int(os.environ.get("ORACLE_GROQ_TPM", "8000")) - 400
        out.append(Provider("groq", GROQ_BASE, os.environ["GROQ_API_KEY"], list(dict.fromkeys([GROQ_MODEL, *PREFERENCE])), size))
    if want in ("auto", "ollama"):
        m = local_model()
        if m:
            size = int(os.environ.get("ORACLE_LLM_CONTEXT", "16000"))
            out.append(Provider("ollama", OLLAMA + "/v1", "ollama", [m], size, 1800))
    return out


def local_model() -> str | None:
    """Best installed Ollama model that can call tools, or None when Ollama isn't running."""
    if os.environ.get("ORACLE_OLLAMA_MODEL"):
        return os.environ["ORACLE_OLLAMA_MODEL"]
    try:
        tags = [m["name"] for m in httpx.get(OLLAMA + "/api/tags", timeout=1.2).json().get("models", [])]
    except (httpx.HTTPError, ValueError, KeyError):
        return None
    for want in LOCAL:
        hits = [t for t in tags if t.startswith(want)]
        if hits:
            return hits[0]
    return None


__all__ = ["Provider", "Reply", "LLMError", "providers", "fit", "tokens", "retry_after", "local_model", "to_openai_tools"]
