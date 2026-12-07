"""Append-only reasoning trace -> logs/agent_trace.jsonl (one JSON object per line).

Every agent step is logged: timestamp, run_id, txn_id, agent, event, tool, a summary, and for tool calls
the FULL list of facts the tool returned. That is what lets a verifier prove that a claim in a case note
came from a tool output (see agents/verify.py later).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import threading
import uuid
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "logs" / "agent_trace.jsonl"
_lock = threading.Lock()


def trace_path() -> Path:
    return Path(os.environ.get("AGENT_TRACE_PATH", DEFAULT_PATH))


class Tracer:
    def __init__(self, txn_id: str, run_id: str | None = None, path: Path | None = None):
        self.txn_id = txn_id
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self.path = Path(path) if path else trace_path()
        self._n = 0

    def _write(self, rec: dict) -> None:
        rec = {"ts": dt.datetime.now().isoformat(timespec="milliseconds"), "run_id": self.run_id,
               "txn_id": self.txn_id, **rec}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, open(self.path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def event(self, agent: str, event: str, summary: str = "", **extra) -> None:
        """Non-tool step: agent_start, llm_call, decision, agent_output, human_decision ..."""
        self._write(dict(agent=agent, event=event, tool=None, summary=summary, **extra))

    def tool_call(self, agent: str, tool: str, args: dict, output: dict) -> str:
        """Log a tool call; returns a call_id like 'a1b2c3d4-3' that evidence items must cite."""
        self._n += 1
        call_id = f"{self.run_id}-{self._n}"
        self._write(dict(agent=agent, event="tool_call", tool=tool, call_id=call_id, args=args,
                         found=output.get("found"), summary=output.get("summary", ""),
                         facts=output.get("facts", [])))
        return call_id


def read_trace(txn_id: str | None = None, run_id: str | None = None, path: Path | None = None) -> list[dict]:
    p = Path(path) if path else trace_path()
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if (txn_id is None or r["txn_id"] == txn_id) and (run_id is None or r["run_id"] == run_id):
            out.append(r)
    return out
