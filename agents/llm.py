"""One thin wrapper for plain (no-tool) LLM calls: logging, caching, and graceful failure.

Caching makes demos repeatable and saves free-tier quota: the same prompt returns the same text.
Set LLM_CACHE=0 to disable.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

from agents import config
from agents.trace import Tracer

CACHE_PATH = Path(__file__).resolve().parent.parent / "logs" / "llm_cache.json"
RETRY_DELAYS = (2, 5, 12, 25)          # seconds between attempts on transient errors
_TRANSIENT = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "500", "INTERNAL", "timed out", "Timeout", "deadline")


def with_retry(call, delays=None):
    """Run call(); retry on transient API errors (overload / rate limit / timeout) with backoff, else raise."""
    delays = RETRY_DELAYS if delays is None else delays
    for i in range(len(delays) + 1):
        try:
            return call()
        except Exception as e:
            if i == len(delays) or not any(t in f"{type(e).__name__} {e}" for t in _TRANSIENT):
                raise
            time.sleep(delays[i])


def _cache_load() -> dict:
    try:
        return json.loads(CACHE_PATH.read_text())
    except Exception:
        return {}


def message_text(msg) -> str:
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)


def ask(system: str, user: str, tracer: Tracer, agent: str) -> str | None:
    """Return the model's text, or None if the call failed (callers must have a fallback)."""
    key = hashlib.sha256(f"{config.MODEL}|{system}|{user}".encode()).hexdigest()
    use_cache = os.environ.get("LLM_CACHE", "1") != "0"
    cache = _cache_load() if use_cache else {}
    if key in cache:
        tracer.event(agent, "llm_call", "cache hit", model=config.MODEL, cached=True, response_preview=cache[key][:200])
        return cache[key]
    t = time.time()
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        llm = config.get_llm()
        out = message_text(with_retry(lambda: llm.invoke([SystemMessage(content=system), HumanMessage(content=user)]))).strip()
    except Exception as e:  # network, quota, bad key...
        tracer.event(agent, "llm_error", f"{type(e).__name__}: {str(e)[:200]}", model=config.MODEL)
        return None
    tracer.event(agent, "llm_call", f"{len(out)} chars in {time.time() - t:.1f}s", model=config.MODEL, cached=False,
                 response_preview=out[:200])
    if use_cache:
        cache[key] = out
        CACHE_PATH.parent.mkdir(exist_ok=True)
        CACHE_PATH.write_text(json.dumps(cache))
    return out


_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[str]:
    """All numbers in a text, normalised (commas removed, trailing .0 dropped)."""
    out = set()
    for m in _NUM.findall(text):
        m = m.replace(",", "").rstrip(".")
        out.add(m[:-2] if m.endswith(".0") else m)
    return out


def ungrounded_numbers(generated: str, source: str) -> set[str]:
    """Numbers the model wrote that do not appear anywhere in the source facts."""
    return numbers_in(generated) - numbers_in(source)


def ask_structured(schema, system: str, user: str, tracer: Tracer, agent: str) -> dict | None:
    """Structured (pydantic) LLM call with the same logging + cache as ask(). Returns a dict or None on failure."""
    key = hashlib.sha256(f"{config.MODEL}|S|{schema.__name__}|{system}|{user}".encode()).hexdigest()
    use_cache = os.environ.get("LLM_CACHE", "1") != "0"
    cache = _cache_load() if use_cache else {}
    if key in cache:
        tracer.event(agent, "llm_call", "cache hit (structured)", model=config.MODEL, cached=True)
        return cache[key]
    t = time.time()
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        chain = config.get_llm().with_structured_output(schema)
        rep = with_retry(lambda: chain.invoke([SystemMessage(content=system), HumanMessage(content=user)]))
        out = rep.model_dump() if hasattr(rep, "model_dump") else dict(rep)
    except Exception as e:
        tracer.event(agent, "llm_error", f"{type(e).__name__}: {str(e)[:200]}", model=config.MODEL)
        return None
    tracer.event(agent, "llm_call", f"structured {schema.__name__} in {time.time() - t:.1f}s", model=config.MODEL, cached=False)
    if use_cache:
        cache[key] = out
        CACHE_PATH.parent.mkdir(exist_ok=True)
        CACHE_PATH.write_text(json.dumps(cache, default=str))
    return out
