"""Triage agent.

Score + decision are computed by code (rule_scorer + spec thresholds): the LLM cannot change them.
The LLM only writes a short plain-English summary, and that summary is rejected if it contains any number
that is not in the tool output (then a deterministic template is used instead).
"""
from __future__ import annotations

import json

from agents.llm import ask, ungrounded_numbers
from agents.trace import Tracer
from tools.rule_scorer import rule_scorer

AGENT = "triage"

SYSTEM = """You are a fraud-triage analyst at a UPI payments company.
Write a plain-English summary of at most 2 sentences about why this payment was flagged.
Rules:
- Use ONLY the facts provided. Every number you write must appear in the facts.
- Do not say the payment is fraud or legitimate; you only describe which risk rules fired.
- If no rule fired, say that no risk rule fired."""


def template_summary(out: dict) -> str:
    fired = [r for r in out["rules"] if r["fired"]]
    if not fired:
        return f"Rule score {out['risk_score']}/100: no risk rule fired."
    return f"Rule score {out['risk_score']}/100. " + "; ".join(r["detail"] for r in fired) + "."


def run_triage(txn_id: str, tracer: Tracer | None = None) -> dict:
    tracer = tracer or Tracer(txn_id)
    tracer.event(AGENT, "agent_start", f"triaging {txn_id}")
    res = rule_scorer(txn_id)
    call_id = tracer.tool_call(AGENT, "rule_scorer", {"txn_id": txn_id}, res)
    if not res["found"]:
        tracer.event(AGENT, "agent_output", res["summary"])
        return dict(found=False, summary=res["summary"], call_id=call_id, run_id=tracer.run_id)

    d = res["data"]
    facts_text = json.dumps(dict(txn=d["txn"], rules=d["rules"], score=d["risk_score"]), default=str)
    summary = ask(SYSTEM, f"Facts:\n{facts_text}", tracer, AGENT)
    source = "llm"
    if summary:
        bad = ungrounded_numbers(summary, facts_text)
        if bad:
            tracer.event(AGENT, "guardrail", f"LLM summary rejected: numbers not in facts: {sorted(bad)}")
            summary, source = None, "template (guardrail)"
    else:
        source = "template (llm unavailable)"
    if not summary:
        summary = template_summary(d)

    out = dict(found=True, txn_id=txn_id, txn=d["txn"], risk_score=d["risk_score"], decision=d["decision"],
               priority=d["priority"], rules=d["rules"], summary=summary, summary_source=source,
               call_id=call_id, run_id=tracer.run_id)
    tracer.event(AGENT, "agent_output", f"{d['decision']} (score {d['risk_score']}, priority {d['priority']})",
                 decision=d["decision"], risk_score=d["risk_score"], summary_source=source)
    return out
