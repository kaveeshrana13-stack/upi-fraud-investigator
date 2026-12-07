"""LangGraph wiring:  triage -> (DISMISS: close)  |  (INVESTIGATE / ESCALATE) investigator -> explainer -> verifier -> human gate (stop).

The graph deliberately STOPS at the human gate with status 'awaiting_human'. Nothing is applied until
agents.human_gate.apply_human_decision is called after a person clicks a button.
"""
from __future__ import annotations

import datetime as dt
from typing import TypedDict

from langgraph.graph import END, StateGraph

from agents.explainer import run_explainer, word_count
from agents.investigator import run_investigator
from agents.store import save_case
from agents.trace import Tracer
from agents.triage import run_triage
from agents.verify import verify_note


class CaseState(TypedDict, total=False):
    txn_id: str
    triage: dict
    investigation: dict
    explanation: dict
    verification: dict
    status: str
    executed_action: str | None


def _dismiss_note(triage: dict, tracer: Tracer) -> dict:
    fired = ", ".join(r["rule"] for r in triage["rules"] if r["fired"]) or "none"
    text = (f"**Dismissed at triage, not sent to a human.**\nINR {triage['txn']['amount_inr']} payment from "
            f"{triage['txn']['sender_id']} to {triage['txn']['receiver_id']}: rule score {triage['risk_score']}/100 is below 30. "
            f"Rules fired: {fired}.")
    return dict(note_text=text, sections=dict(what_happened="", why_flagged="", evidence_for=[], evidence_against=[], inferences=[]),
                priority="none", word_count=word_count(text), source="triage_dismiss", executed=False, run_id=tracer.run_id)


def build_graph(tracer: Tracer, writer=None, loop_fn=None, extract_fn=None):
    def n_triage(s):
        return {"triage": run_triage(s["txn_id"], tracer)}

    def route(s):
        t = s["triage"]
        return "close_dismissed" if (not t.get("found") or t["decision"] == "DISMISS") else "investigator"

    def n_investigator(s):
        return {"investigation": run_investigator(s["triage"], tracer, loop_fn, extract_fn)}

    def n_explainer(s):
        return {"explanation": run_explainer(s["triage"], s["investigation"], tracer, writer)}

    def n_verify(s):
        v = verify_note(s["triage"], s["investigation"], s["explanation"], tracer.path)
        tracer.event("verifier", "verification", "PASSED" if v["passed"] else "FAILED: " + "; ".join(
            c["name"] for c in v["checks"] if not c["ok"]), checks=v["checks"])
        return {"verification": v}

    def n_dismiss(s):
        if not s["triage"].get("found"):
            return {"status": "error", "executed_action": None}
        ex = _dismiss_note(s["triage"], tracer)
        tracer.event("triage", "dismissed", "dismissed at triage; no investigation, no human review", executed=False)
        return {"explanation": ex, "investigation": None, "verification": dict(passed=True, checks=[
            dict(name="no evidence claims made (dismissed at triage)", ok=True, detail="")]),
                "status": "dismissed", "executed_action": None}

    def n_gate(s):
        tracer.event("human_gate", "awaiting_human", "case note ready; NOTHING executed until a human decides",
                     priority=s["triage"]["priority"], executed=False)
        return {"status": "awaiting_human", "executed_action": None}

    g = StateGraph(CaseState)
    for name, fn in [("triage", n_triage), ("investigator", n_investigator), ("explainer", n_explainer),
                     ("verifier", n_verify), ("close_dismissed", n_dismiss), ("human_gate", n_gate)]:
        g.add_node(name, fn)
    g.set_entry_point("triage")
    g.add_conditional_edges("triage", route, {"investigator": "investigator", "close_dismissed": "close_dismissed"})
    g.add_edge("investigator", "explainer")
    g.add_edge("explainer", "verifier")
    g.add_edge("verifier", "human_gate")
    g.add_edge("human_gate", END)
    g.add_edge("close_dismissed", END)
    return g.compile()


def run_case(txn_id: str, tracer: Tracer | None = None, writer=None, loop_fn=None, extract_fn=None, save: bool = True) -> dict:
    tracer = tracer or Tracer(txn_id)
    final = build_graph(tracer, writer, loop_fn, extract_fn).invoke({"txn_id": txn_id})
    case = dict(txn_id=txn_id, run_id=tracer.run_id, created_at=dt.datetime.now().isoformat(timespec="seconds"),
                deepened=0, human=None, **{k: final.get(k) for k in
                ("triage", "investigation", "explanation", "verification", "status", "executed_action")})
    if save:
        save_case(case)
    return case


def deepen_case(case: dict, writer=None, loop_fn=None, extract_fn=None, save: bool = True) -> dict:
    """'More evidence' button: one more investigation round (fresh tool budget), then re-explain and re-verify."""
    if case["investigation"] is None:
        raise ValueError("a dismissed case has no investigation to deepen")
    if case["deepened"] >= 2:
        raise ValueError("maximum of 2 extra evidence rounds reached")
    tracer = Tracer(case["txn_id"], run_id=case["run_id"])
    inv0 = case["investigation"]
    asked = "; ".join(inv0.get("open_questions", [])) or "look for anything the first round missed"
    already = ", ".join(inv0.get("tools_called", []))
    inv = run_investigator(case["triage"], tracer, loop_fn, extract_fn,
                           extra_instruction=f"Open questions: {asked}. Tools already used: {already}. Check different angles "
                                             f"(other IDs seen in earlier results, other windows).")
    expl = run_explainer(case["triage"], inv, tracer, writer)
    ver = verify_note(case["triage"], inv, expl, tracer.path)
    tracer.event("verifier", "verification", "PASSED" if ver["passed"] else "FAILED", checks=ver["checks"])
    case.update(investigation=inv, explanation=expl, verification=ver, status="awaiting_human", deepened=case["deepened"] + 1)
    if save:
        save_case(case)
    return case
