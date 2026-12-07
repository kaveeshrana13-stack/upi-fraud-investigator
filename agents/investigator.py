"""Investigator agent.

Phase 1 (agentic): Gemini decides which of the 6 real tools to call, up to MAX_TOOL_CALLS, reading each result.
Phase 2 (extraction): Gemini selects the decision-relevant facts as REFERENCES (call_id, fact_index, supports, why).
Code then resolves each reference against the saved tool outputs (agents/evidence.py), so tool, finding and
value are copied from real outputs and can never be invented.

Code (not the LLM) injects the transaction timestamp as `as_of` into every tool call.
"""
from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel

from agents import config
from agents.evidence import Registry, independent_signals, resolve_evidence
from agents.llm import message_text, with_retry
from agents.trace import Tracer
from tools import TOOLS
from tools.common import query
from tools.context import get_calendar_context

AGENT = "investigator"
MAX_TOOL_CALLS = 8
MAX_TURNS = 10

LOOP_SYSTEM = """You are a senior fraud investigator at a UPI payments company. A payment has been flagged.
Use the tools to gather evidence. Rules:
- Only information returned by tools counts as evidence. If a tool says "no data found", accept that.
- Look for evidence on BOTH sides: reasons the payment could be fraud AND innocent explanations
  (festival or sale days, travel, known contacts, routine habits, established merchants).
- But beware camouflage: a festival date does not excuse a brand-new device or a days-old merchant;
  an old merchant can still suddenly receive abnormal payments; a "known" receiver can have been warmed up with tiny payments.
- Plan briefly: start with the user's normal behaviour (get_user_history), then check what the rules and the
  case suggest: the device, the receiver (pass sender_id to see this sender's payment sequence to it),
  recent velocity, the beneficiary graph, and the merchant profile when the receiver id starts with MERCH_.
- Do not repeat calls. You have at most 8 tool calls. Do NOT give a verdict. When you have enough, reply with the single word DONE."""

EXTRACT_SYSTEM = """You turn tool results into an evidence list for a fraud analyst.
Select the 6 to 12 facts that matter most for deciding whether this payment is fraud, INCLUDING the strongest
facts on BOTH sides (supporting fraud and supporting legitimate activity) when they exist.
For each, give the exact call_id and fact_index shown in brackets, e.g. call_id=ab12cd34-3 and [4] means fact_index 4.
supports = "fraud" if the fact makes fraud more likely, "legit" if it makes fraud less likely, else "neutral".
why = one short sentence. Every number in 'why' must appear in that fact. Never cite a call_id or index that is not shown.
Selection rules:
- For EVERY tool that was called (except the calendar), include at least one fact from it: its most informative one.
- Facts about CHANGE relative to an entity's own baseline are the most informative: ratios, spikes, crowds of senders,
  escalating sequences, new devices, money passing straight through. Prefer them over static facts.
- Static comfort facts (home city matches, merchant is old, device is old) are weak on their own. An old merchant that
  suddenly receives abnormal payments is NOT legitimate just because it is old. Mark such facts "neutral" unless nothing
  contradicts them.
- If the calendar shows an event on the payment date, include that calendar fact. Reason from the transaction's
  merchant_category: mark it "legit" only when the event plausibly explains that category (e.g. jewellery on Dhanteras
  or in wedding season, sweets or clothes at Diwali, electronics on a sale day) AND the receiver is a merchant.
  A payment to a person, or a category the event does not explain, makes it "neutral".
- Do not pad the list with generic counts.
Also list up to 3 open_questions the data could not answer."""


class EvidenceRef(BaseModel):
    call_id: str
    fact_index: int
    supports: Literal["fraud", "legit", "neutral"]
    why: str


class EvidenceReport(BaseModel):
    evidence: list[EvidenceRef]
    open_questions: list[str] = []


def txn_brief(txn_id: str) -> tuple[str, dict]:
    row = query("SELECT * FROM transactions WHERE txn_id=?", (txn_id,)).iloc[0]
    d = dict(txn_id=txn_id, timestamp=row.timestamp, sender_id=row.sender_id, receiver_id=row.receiver_id,
             receiver_type=row.receiver_type, merchant_category=row.merchant_category, amount_inr=int(row.amount_inr),
             device_id=row.sender_device_id, location_city=row.location_city, upi_app=row.upi_app)
    return json.dumps(d), d


def make_tools(as_of: str, tracer: Tracer, reg: Registry, budget: dict):
    """LangChain tool wrappers over the real functions; as_of is injected here, never chosen by the LLM."""
    from langchain_core.tools import tool
    done: dict[str, str] = {}

    def run(name: str, **kw) -> str:
        key = name + json.dumps(kw, sort_keys=True)
        if key in done:
            return f"(duplicate call; same result as {done[key]})"
        if budget["used"] >= MAX_TOOL_CALLS:
            return "Tool budget exhausted. Reply DONE."
        budget["used"] += 1
        out = TOOLS[name](as_of=as_of, **kw)
        cid = tracer.tool_call(AGENT, name, dict(as_of=as_of, **kw), out)
        reg.add(cid, name, kw, out)
        done[key] = cid
        return reg.render(cid)

    @tool
    def get_user_history(sender_id: str, days: int = 30) -> str:
        """Sender's normal behaviour before this payment: average/median spend, home city, devices, categories,
        night-time habits, credits received and money in vs out over 24h."""
        return run("get_user_history", sender_id=sender_id, days=days)

    @tool
    def get_device_history(device_id: str) -> str:
        """Age of a device, which accounts have used it, and whether those accounts had other devices before."""
        return run("get_device_history", device_id=device_id)

    @tool
    def get_receiver_history(receiver_id: str, sender_id: str) -> str:
        """Who has paid this receiver (crowd size, recency) and this sender's own earlier payments to it, in order."""
        return run("get_receiver_history", receiver_id=receiver_id, sender_id=sender_id)

    @tool
    def get_velocity(sender_id: str, window_minutes: int = 10) -> str:
        """Burst statistics for the sender: payment counts, amounts and new receivers over 10 min, 60 min, 24h, 72h."""
        return run("get_velocity", sender_id=sender_id, window_minutes=window_minutes)

    @tool
    def get_beneficiary_graph(sender_id: str, depth: int = 2) -> str:
        """Counterparty network around the sender: first-time person receivers, inbound crowds at each node,
        and money in vs out (pass-through)."""
        return run("get_beneficiary_graph", sender_id=sender_id, depth=depth)

    @tool
    def get_merchant_profile(receiver_id: str) -> str:
        """For merchant receivers (MERCH_...): age, category, recent volume and ticket size vs its own history."""
        return run("get_merchant_profile", receiver_id=receiver_id)

    return [get_user_history, get_device_history, get_receiver_history, get_velocity, get_beneficiary_graph,
            get_merchant_profile]


def default_loop(brief: str, tools: list, tracer: Tracer) -> None:
    """Phase 1: the tool-calling loop."""
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
    by_name = {t.name: t for t in tools}
    llm = config.get_llm().bind_tools(tools)
    msgs = [SystemMessage(content=LOOP_SYSTEM), HumanMessage(content=brief)]
    for _ in range(MAX_TURNS):
        r = with_retry(lambda: llm.invoke(msgs))
        msgs.append(r)
        text = message_text(r).strip()
        if text:
            tracer.event(AGENT, "llm_reasoning", text[:400])
        if not r.tool_calls:
            return
        for c in r.tool_calls:
            if c["name"] not in by_name:
                out = f"unknown tool {c['name']}"
            else:
                try:
                    out = by_name[c["name"]].invoke(c["args"])
                except Exception as e:
                    out = f"tool error: {type(e).__name__}: {e}"
            msgs.append(ToolMessage(content=out, tool_call_id=c["id"], name=c["name"]))


def default_extract(brief: str, evidence_text: str) -> dict:
    """Phase 2: choose decision-relevant facts as references."""
    llm = config.get_llm().with_structured_output(EvidenceReport)
    from langchain_core.messages import HumanMessage, SystemMessage
    msgs = [SystemMessage(content=EXTRACT_SYSTEM), HumanMessage(content=f"CASE:\n{brief}\n\nTOOL RESULTS:\n{evidence_text}")]
    rep = with_retry(lambda: llm.invoke(msgs))
    return rep.model_dump() if hasattr(rep, "model_dump") else dict(rep)


def run_investigator(triage: dict, tracer: Tracer, loop_fn=None, extract_fn=None, extra_instruction: str = "") -> dict:
    txn_id = triage["txn_id"]
    tracer.event(AGENT, "agent_start", f"investigating {txn_id} (priority {triage.get('priority')})")
    brief_json, txn = txn_brief(txn_id)
    reg = Registry.from_trace(tracer.run_id, tracer.path)          # includes triage's rule_scorer call

    cal_id = next((cid for cid, c in reg.calls.items() if c["tool"] == "get_calendar_context"), None)
    if cal_id is None:                                              # context call, run by code, logged like a tool
        cal = get_calendar_context(txn["timestamp"])
        cal_id = tracer.tool_call(AGENT, "get_calendar_context", dict(as_of=txn["timestamp"]), cal)
        reg.add(cal_id, "get_calendar_context", dict(as_of=txn["timestamp"]), cal)

    brief = (f"FLAGGED TRANSACTION (given): {brief_json}\n\nTRIAGE: score {triage['risk_score']}/100, "
             f"decision {triage['decision']}, priority {triage['priority']}.\nRules fired: "
             + "; ".join(r["detail"] for r in triage["rules"] if r["fired"]) + "\n\n"
             f"CALENDAR CONTEXT:\n{reg.render(cal_id)}")
    if extra_instruction:
        brief += "\n\nFOLLOW-UP REQUESTED BY THE HUMAN REVIEWER (gather NEW evidence, do not repeat earlier calls):\n" + extra_instruction

    budget = dict(used=0)
    tools = make_tools(txn["timestamp"], tracer, reg, budget)
    status, error = "ok", None
    try:
        (loop_fn or default_loop)(brief, tools, tracer)
    except Exception as e:
        status, error = "incomplete", f"{type(e).__name__}: {str(e)[:200]}"
        tracer.event(AGENT, "llm_error", f"investigation loop failed: {error}")

    report = dict(evidence=[], open_questions=[])
    try:
        report = (extract_fn or default_extract)(brief, reg.render_all())
    except Exception as e:
        status, error = "incomplete", f"evidence extraction failed: {type(e).__name__}: {str(e)[:200]}"
        tracer.event(AGENT, "llm_error", error)

    evidence, rejected = resolve_evidence([dict(x) for x in report.get("evidence", [])], reg, extra_source=brief)
    for r in rejected:
        tracer.event(AGENT, "guardrail", f"evidence rejected: {r['reason']}", item=r["item"])
    if not evidence:
        status = "incomplete"
    tools_called = [c["tool"] for cid, c in reg.calls.items() if cid != cal_id and c["tool"] != "rule_scorer"]
    out = dict(status=status, error=error, txn_id=txn_id, txn=txn, evidence=evidence, rejected=rejected,
               open_questions=report.get("open_questions", [])[:3], tools_called=tools_called,
               fraud_signal_families=independent_signals(evidence, "fraud"),
               legit_signal_families=independent_signals(evidence, "legit"),
               run_id=tracer.run_id)
    tracer.event(AGENT, "agent_output",
                 f"{len(evidence)} evidence items ({sum(e['supports'] == 'fraud' for e in evidence)} fraud, "
                 f"{sum(e['supports'] == 'legit' for e in evidence)} legit) from {len(tools_called)} tool calls; status {status}",
                 fraud_signal_families=out["fraud_signal_families"], legit_signal_families=out["legit_signal_families"])
    return out
