"""Evidence plumbing: a registry of every tool output in a run, and resolution of evidence references.

An evidence item written by the LLM is only a REFERENCE {call_id, fact_index, supports, why}.
Tool name, finding and value are always copied from the registry, so they cannot be invented.
"""
from __future__ import annotations

import json
from pathlib import Path

from agents.llm import ungrounded_numbers
from agents.trace import read_trace

# Which independent kind of signal does a fact belong to? (amount-vs-history and user-history are ONE family,
# so the same "unusual amount" cannot be counted twice when judging whether 2+ independent signals exist.)
TOOL_FAMILY = {"get_user_history": "behaviour", "get_device_history": "device", "get_receiver_history": "receiver",
               "get_velocity": "velocity", "get_beneficiary_graph": "network", "get_merchant_profile": "merchant",
               "get_calendar_context": "context", "rule_scorer": "rules"}
RULE_FAMILY = {"velocity": "velocity", "amount_vs_avg": "behaviour", "new_device": "device", "odd_hour": "timing",
               "new_receiver": "receiver", "network_burst": "network"}
NON_SIGNAL_FAMILIES = {"context", "rules"}      # context explains, rules summarise: neither is an independent signal


def family_of(tool: str, finding: str) -> str:
    if tool == "rule_scorer":
        for rule, fam in RULE_FAMILY.items():
            if f": {rule} " in finding or finding.endswith(f": {rule}"):
                return fam
        return "rules"
    return TOOL_FAMILY.get(tool, "other")


class Registry:
    def __init__(self):
        self.calls: dict[str, dict] = {}

    def add(self, call_id: str, tool: str, args: dict, output: dict) -> None:
        self.calls[call_id] = dict(tool=tool, args=args, found=output.get("found"),
                                   summary=output.get("summary", ""), facts=output.get("facts", []))

    @classmethod
    def from_trace(cls, run_id: str, path: Path | None = None) -> "Registry":
        reg = cls()
        for r in read_trace(run_id=run_id, path=path):
            if r["event"] == "tool_call":
                reg.add(r["call_id"], r["tool"], r.get("args", {}), r)
        return reg

    def fact(self, call_id: str, idx: int) -> dict | None:
        c = self.calls.get(call_id)
        if not c or not isinstance(idx, int) or not (0 <= idx < len(c["facts"])):
            return None
        return c["facts"][idx]

    def text(self, call_id: str) -> str:
        c = self.calls.get(call_id)
        return json.dumps([c["summary"], c["facts"]], default=str) if c else ""

    def render(self, call_id: str, max_val: int = 320) -> str:
        c = self.calls[call_id]
        lines = [f"call_id={call_id} tool={c['tool']} args={json.dumps(c['args'], default=str)}", f"  summary: {c['summary']}"]
        for i, f in enumerate(c["facts"]):
            v = json.dumps(f["value"], default=str) if not isinstance(f["value"], str) else f["value"]
            lines.append(f"  [{i}] {f['finding']}: {v[:max_val]}")
        return "\n".join(lines)

    def render_all(self) -> str:
        return "\n\n".join(self.render(cid) for cid in self.calls)


def resolve_evidence(items: list[dict], reg: Registry, extra_source: str = "", limit: int = 12):
    """Turn LLM evidence references into verified evidence items. Returns (evidence, rejected)."""
    evidence, rejected, seen = [], [], set()
    for it in items:
        cid, idx = str(it.get("call_id", "")), it.get("fact_index")
        f = reg.fact(cid, idx)
        if f is None:
            rejected.append(dict(item=it, reason="call_id/fact_index not found in tool outputs"))
            continue
        if (cid, idx) in seen:
            rejected.append(dict(item=it, reason="duplicate citation"))
            continue
        sup = it.get("supports", "neutral")
        if sup not in ("fraud", "legit", "neutral"):
            sup = "neutral"
        why = str(it.get("why", "")).strip()
        bad = ungrounded_numbers(why, reg.text(cid) + extra_source)
        if bad:
            rejected.append(dict(item=it, reason=f"'why' text contained numbers not in the cited tool output: {sorted(bad)}"))
            why = "(explanation removed: it contained numbers not found in the cited tool output)"
        c = reg.calls[cid]
        seen.add((cid, idx))
        evidence.append(dict(id=f"E{len(evidence) + 1}", tool=c["tool"], call_id=cid, fact_index=idx,
                             finding=f["finding"], value=f["value"], supports=sup, why=why,
                             family=family_of(c["tool"], f["finding"])))
        if len(evidence) >= limit:
            break
    return evidence, rejected


def independent_signals(evidence: list[dict], side: str) -> list[str]:
    """Distinct signal families among evidence supporting `side` ('fraud' or 'legit')."""
    return sorted({e["family"] for e in evidence if e["supports"] == side and e["family"] not in NON_SIGNAL_FAMILIES})
