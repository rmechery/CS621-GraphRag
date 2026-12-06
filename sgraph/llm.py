"""OpenRouter chat client for E5 (trimmed from the old repo's llm.py).

Temperature 0, reasoning off, at most MAX_TOKENS of answer. The key comes from OPENROUTER_API_KEY in the
environment or in the repo's .env (gitignored). Retries rate limits and transient server errors; HTTP 402 (out
of credit) raises BudgetExhausted so a run can stop with everything so far saved.
"""
import os
import time
from dataclasses import dataclass

import requests

from .data import ROOT

OPENROUTER_URL = "https://openrouter.ai/api/v1"
MODELS = {"deepseek-v4-pro": "deepseek/deepseek-v4-pro",  # main model
          "qwen3-coder-next": "qwen/qwen3-coder-next"}     # light model
MAX_TOKENS = 2048
RETRY_STATUS = {429, 500, 502, 503, 504}

PROMPT = """You are an expert SQLite developer. Using only the schema below, write one SQLite query that answers the question.
Return only the SQL in a ```sql code block. Do not explain.
Always write your best query; assume the data needed to answer exists in these tables.

### Schema
{schema}
{knowledge}
### Question
{question}
"""


class BudgetExhausted(RuntimeError):
    """OpenRouter refused the call for lack of credit (HTTP 402)."""


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    output_tokens: int
    cost_usd: float
    seconds: float
    finish_reason: str | None = None
    host: str | None = None


def build_prompt(schema_text: str, question: str, knowledge: str | None = None) -> str:
    k = f"\n### External knowledge\n{knowledge}\n" if knowledge else ""
    return PROMPT.format(schema=schema_text, knowledge=k, question=question)


def api_key() -> str | None:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() == "OPENROUTER_API_KEY" and v.strip():
                return v.strip().strip("'\"")
    return None


def generate(prompt: str, model: str, timeout: float = 300, tries: int = 5) -> Generation:
    """One chat completion. `model` is an OpenRouter id, e.g. deepseek/deepseek-v4-pro."""
    key = api_key()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (environment or .env)")
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "max_tokens": MAX_TOKENS, "usage": {"include": True}, "reasoning": {"enabled": False}}
    for attempt in range(tries):
        t0 = time.perf_counter()
        r = requests.post(f"{OPENROUTER_URL}/chat/completions", json=body, timeout=timeout,
                          headers={"Authorization": f"Bearer {key}"})
        seconds = time.perf_counter() - t0
        if r.status_code == 402:
            raise BudgetExhausted(r.text[:300])
        if r.status_code in RETRY_STATUS and attempt < tries - 1:
            time.sleep(min(5 * 2 ** attempt, 60))
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        d = r.json()
        if "error" in d:  # OpenRouter can return 200 with an error body
            if attempt < tries - 1:
                time.sleep(min(5 * 2 ** attempt, 60))
                continue
            raise RuntimeError(f"OpenRouter error: {str(d['error'])[:300]}")
        u, choice = d.get("usage") or {}, d["choices"][0]
        return Generation(choice["message"].get("content") or "", u.get("prompt_tokens", 0),
                          u.get("completion_tokens", 0), float(u.get("cost") or 0.0), seconds,
                          choice.get("finish_reason"), d.get("provider"))
    raise RuntimeError("unreachable")


# ---- E5b: chat with tools, and query embeddings ----------------------------------------------------
@dataclass
class ChatTurn:
    message: dict  # the assistant message as returned (role, content, tool_calls)
    prompt_tokens: int
    output_tokens: int
    cost_usd: float
    seconds: float
    finish_reason: str | None = None
    host: str | None = None


def _post(path: str, body: dict, timeout: float = 300, tries: int = 5) -> tuple[dict, float]:
    key = api_key()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (environment or .env)")
    for attempt in range(tries):
        t0 = time.perf_counter()
        r = requests.post(f"{OPENROUTER_URL}{path}", json=body, timeout=timeout,
                          headers={"Authorization": f"Bearer {key}"})
        seconds = time.perf_counter() - t0
        if r.status_code == 402:
            raise BudgetExhausted(r.text[:300])
        retry = r.status_code in RETRY_STATUS or (r.status_code < 400 and "error" in r.json())
        if retry and attempt < tries - 1:
            time.sleep(min(5 * 2 ** attempt, 60))
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        d = r.json()
        if "error" in d:
            raise RuntimeError(f"OpenRouter error: {str(d['error'])[:300]}")
        return d, seconds
    raise RuntimeError("unreachable")


def chat(messages: list[dict], model: str, tools: list[dict] | None = None, tool_choice=None,
         max_tokens: int = MAX_TOKENS) -> ChatTurn:
    """One assistant turn (OpenAI-style tool calling through OpenRouter), temperature 0, reasoning off."""
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
            "usage": {"include": True}, "reasoning": {"enabled": False}}
    if tools:
        body["tools"] = tools
    if tool_choice:
        body["tool_choice"] = tool_choice
    d, seconds = _post("/chat/completions", body)
    u, choice = d.get("usage") or {}, d["choices"][0]
    msg = {k: v for k, v in choice["message"].items() if k in ("role", "content", "tool_calls")}
    msg["role"] = "assistant"
    return ChatTurn(msg, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), float(u.get("cost") or 0.0),
                    seconds, choice.get("finish_reason"), d.get("provider"))


def embed(texts: list[str], model: str = "qwen/qwen3-embedding-8b") -> list[list[float]]:
    d, _ = _post("/embeddings", {"model": model, "input": texts}, timeout=120)
    return [e["embedding"] for e in sorted(d["data"], key=lambda e: e["index"])]
