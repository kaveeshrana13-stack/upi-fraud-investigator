"""Independent audit of a finished case note against the saved trace file (not against in-memory objects)."""
from __future__ import annotations

import json
import re
from pathlib import Path

from agents.evidence import Registry
from agents.explainer import MAX_WORDS, _cited_ids, word_count
from agents.llm import numbers_in


def verify_note(triage: dict, inv: dict, expl: dict, trace_path: Path | None = None) -> dict:
    reg = Registry.from_trace(expl["run_id"], trace_path)          # re-read from disk
    ev = {e["id"]: e for e in inv.get("evidence", [])}
    checks = []

    def add(name, ok, detail=""):
        checks.append(dict(name=name, ok=bool(ok), detail=detail))

    add("word limit", expl["word_count"] <= MAX_WORDS and word_count(expl["note_text"]) <= MAX_WORDS,
        f"{word_count(expl['note_text'])} words (max {MAX_WORDS})")
    bullets = [(f, b) for f in ("evidence_for", "evidence_against", "inferences") for b in expl["sections"].get(f, [])]
    uncited = [b for _, b in bullets if not _cited_ids(b)]
    add("every evidence bullet and inference cites evidence ids", not uncited, f"{len(bullets)} bullets, {len(uncited)} uncited")
    trace_bad, side_bad, num_bad = [], [], []
    for field, b in bullets:
        for i in _cited_ids(b):
            e = ev.get(i)
            f = reg.fact(e["call_id"], e["fact_index"]) if e else None
            if not e or f is None or f["finding"] != e["finding"] or f["value"] != e["value"]:
                trace_bad.append(i)
            elif field != "inferences" and e["supports"] != ("fraud" if field == "evidence_for" else "legit"):
                side_bad.append(i)
        src = " ".join(f"{ev[i]['finding']} {json.dumps(ev[i]['value'], default=str)}" for i in _cited_ids(b) if i in ev)
        src += json.dumps(triage["txn"], default=str)
        if numbers_in(re.sub(r"\[E\d+\]", "", b)) - numbers_in(src):
            num_bad.append(b[:50])
    add("every cited fact exists unchanged in the trace log", not trace_bad, f"mismatched: {sorted(set(trace_bad))}" if trace_bad else f"{len(set(i for _, b in bullets for i in _cited_ids(b)))} citations matched")
    add("bullets cite evidence on the correct side", not side_bad, f"wrong side: {sorted(set(side_bad))}" if side_bad else "")
    add("numbers in bullets appear in the cited tool output", not num_bad, f"ungrounded: {num_bad}" if num_bad else "")
    add("no action executed by the agent", expl.get("executed") is False, "note only; awaiting human decision")
    return dict(passed=all(c["ok"] for c in checks), checks=checks)
