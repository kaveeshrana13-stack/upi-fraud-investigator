"""Explainer agent: writes the case note (<=200 words) for the human approver. It gives NO verdict.

The note has: what happened, why it was flagged, evidence for, evidence against, and labelled INFERENCES
(the model's own reasoning, e.g. "jewellery + wedding season"), each tied to cited facts.
The LLM drafts; plain Python then
  1. cleans the draft (every bullet must cite real evidence ids, on the right side, with grounded numbers),
  2. falls back to a deterministic template if the draft cannot be repaired.
Nothing is executed here; the human decides (agents/human_gate.py).
"""
from __future__ import annotations

import json
import re
from pydantic import BaseModel

from agents.llm import ask_structured, numbers_in
from agents.trace import Tracer

AGENT = "explainer"
MAX_WORDS = 200
STRUCTURAL_LABELS = ["pass-through", "mule", "fan-in", "fan-out", "burst"]


class CaseNote(BaseModel):
    what_happened: str
    why_flagged: str
    evidence_for: list[str]
    evidence_against: list[str]
    inferences: list[str] = []


SYSTEM = """You write the case note for a human fraud analyst at a UPI payments company. The human makes the decision,
so you give NO verdict and NO recommendation: you lay out the facts and your reasoning clearly.
Fields: what_happened (1-2 sentences), why_flagged (1-2 sentences: which risk rules fired and what looked unusual),
evidence_for (2-4 bullets: facts pointing to fraud), evidence_against (1-3 bullets: facts pointing to a genuine payment;
empty only if none exist), inferences (0-2 bullets: your own reasoning that connects facts).
HARD RULES
- The whole note must be 170 words or fewer.
- Every bullet MUST end with the evidence id(s) it relies on, in square brackets, e.g. "... [E3]" or "... [E2][E5]".
- evidence_for may cite ONLY evidence marked supports=fraud. evidence_against may cite ONLY evidence marked supports=legit.
- An inference may cite evidence of any side. Start it with "Inference:" and say what it concludes, e.g.
  "Inference: a large jewellery payment during peak wedding season is plausible [E4][E1]". The merchant category and
  the date are in the transaction details; when a calendar event is cited, name the merchant category it relates to,
  and do not claim an event explains a payment to a person or an unrelated category. An inference may make the payment look more or less suspicious, but it must
  be tied to cited facts and must not state any new number.
- Every number you write must appear in the cited evidence or in the transaction details. Never invent a transaction, device or amount.
- Plain English a non-technical manager can follow.
- Do not use labels such as pass-through, mule, fan-in, fan-out or burst unless a cited evidence item shows exactly that.
HOW TO WEIGH THE EVIDENCE (help the human see what matters)
STRONG fraud signals: a brand-new device combined with a new location or abnormal amount; a merchant registered only days ago;
  a receiver collecting from many strangers or "warmed up" with tiny then escalating payments; money passing straight through
  an account; many first-time person receivers; a long-established merchant suddenly receiving abnormal ticket sizes.
WEAK fraud signals (common in genuine activity): amount above the sender's average; a first payment to a receiver; several
  purchases within minutes at long-established merchants; night hours; a new phone on its own.
TRUSTED context: long-standing device, home city (or travel explanation), established merchant or known receiver, earlier
  payments to the same receiver, a plausible calendar reason (festival, sale, wedding season) matching the merchant category, habit.
A festival date, an old merchant or a matching home city never excuse a brand-new device, a days-old merchant or abnormal spikes.
Mention this in the note when it applies. Lead with the strongest facts."""


def _cited_ids(text: str) -> list[str]:
    return re.findall(r"\[(E\d+)\]", text)


def clean_note(raw: dict, evidence: list[dict], brief_text: str, txn_text: str | None = None) -> tuple[dict, list[str]]:
    """Drop bullets that cite nothing / unknown ids / the wrong side / ungrounded numbers.
    Bullets are checked against ONLY the evidence they cite (+ the raw transaction), exactly as the verifier does."""
    txn_text = brief_text if txn_text is None else txn_text
    by_id = {e["id"]: e for e in evidence}
    problems, out = [], dict(raw)
    for field, side in (("evidence_for", "fraud"), ("evidence_against", "legit"), ("inferences", None)):
        kept = []
        for b in raw.get(field, []) or []:
            ids = _cited_ids(b)
            if not ids:
                problems.append(f"{field}: bullet cites no evidence id: {b[:60]!r}"); continue
            if any(i not in by_id for i in ids):
                problems.append(f"{field}: unknown evidence id in {b[:60]!r}"); continue
            if side and any(by_id[i]["supports"] != side for i in ids):
                problems.append(f"{field}: bullet cites evidence on the wrong side: {b[:60]!r}"); continue
            src = txn_text + " ".join(f"{by_id[i]['finding']} {json.dumps(by_id[i]['value'], default=str)}" for i in ids)
            bad = numbers_in(re.sub(r"\[E\d+\]", "", b)) - numbers_in(src)
            if bad:
                problems.append(f"{field}: numbers not in cited evidence {sorted(bad)}: {b[:60]!r}"); continue
            kept.append(b.strip())
        out[field] = kept
    allsrc = brief_text + " ".join(f"{e['finding']} {json.dumps(e['value'], default=str)}" for e in evidence)
    for field in ("what_happened", "why_flagged"):
        bad = numbers_in(raw.get(field, "")) - numbers_in(allsrc)
        if bad:
            problems.append(f"{field}: numbers not in transaction/evidence {sorted(bad)}")
            out[field] = ""
            continue
        # structural labels are factual claims: only allowed if the evidence itself uses the term
        low, srclow = raw.get(field, "").lower().replace("_", "-"), allsrc.lower().replace("_", "-")
        unsupported = [w for w in STRUCTURAL_LABELS if w in low and w not in srclow]
        if unsupported:
            problems.append(f"{field}: claims {unsupported} but no cited evidence shows it")
            out[field] = ""
    return out, problems


def render(note: dict, priority: str = "normal") -> str:
    bl = lambda xs: "\n".join(f"- {x}" for x in xs) if xs else "- none found"
    s = (f"**What happened**\n{note['what_happened'].strip() or 'See transaction details.'}\n\n"
         f"**Why it was flagged**\n{note['why_flagged'].strip() or 'No clear reason stated.'}\n\n"
         f"**Evidence for fraud**\n{bl(note['evidence_for'])}\n\n**Evidence against**\n{bl(note['evidence_against'])}")
    if note.get("inferences"):
        s += f"\n\n**Inferences (model reasoning, tied to cited facts)**\n{bl(note['inferences'])}"
    return s


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9₹]+(?:[.,'’-][A-Za-z0-9]+)*", re.sub(r"\[E\d+\]", "", text)))


def _short(x, n=16) -> str:
    w = str(x).split()
    return " ".join(w[:n]) + ("…" if len(w) > n else "")


def template_note(triage: dict, inv: dict) -> dict:
    """Deterministic, LLM-free note built straight from evidence."""
    t = triage["txn"]
    ev = inv.get("evidence", [])
    fr = [e for e in ev if e["supports"] == "fraud"][:3]
    lg = [e for e in ev if e["supports"] == "legit"][:2]
    fmt = lambda e: f"{e['finding']}: {_short(json.dumps(e['value']) if not isinstance(e['value'], str) else e['value'], 14)} [{e['id']}]"
    fired = ", ".join(r["rule"] for r in triage["rules"] if r["fired"]) or "none"
    return dict(what_happened=f"INR {t['amount_inr']} payment from {t['sender_id']} to {t['receiver_id']} at {t['timestamp']}.",
                why_flagged=f"Triage score {triage['risk_score']}/100; rules fired: {fired}.",
                evidence_for=[fmt(e) for e in fr], evidence_against=[fmt(e) for e in lg], inferences=[])


def run_explainer(triage: dict, inv: dict, tracer: Tracer, writer=None) -> dict:
    tracer.event(AGENT, "agent_start", f"explaining {triage['txn_id']}")
    ev = inv.get("evidence", [])
    brief = json.dumps(dict(txn=triage["txn"], rules=[r["detail"] for r in triage["rules"] if r["fired"]],
                            score=triage["risk_score"]), default=str)
    ev_text = "\n".join(f"{e['id']} [supports={e['supports']}] ({e['tool']}) {e['finding']}: "
                        f"{json.dumps(e['value'], default=str) if not isinstance(e['value'], str) else e['value']}" for e in ev)
    user = (f"TRANSACTION AND TRIAGE: {brief}\n\nEVIDENCE (cite ids):\n{ev_text}\n\n"
            f"Open questions: {inv.get('open_questions', [])}")

    note, source = None, "llm"
    if ev:
        write = writer or (lambda s, u: ask_structured(CaseNote, s, u, tracer, AGENT))
        prompt, best, best_n = user, None, 99
        for attempt in range(2):
            raw = write(SYSTEM, prompt)
            if not raw:
                break
            cleaned, problems = clean_note(raw, ev, brief, json.dumps(triage["txn"], default=str))
            for p in problems:
                tracer.event(AGENT, "guardrail", f"draft repaired: {p}")
            cand = dict(cleaned)
            wc = word_count(render(cand))
            usable = bool(cleaned["evidence_for"]) or not any(e["supports"] == "fraud" for e in ev)
            if wc > MAX_WORDS - 5:
                problems = problems + [f"too long ({wc} words)"]
                usable = False
            if usable and len(problems) < best_n:
                best, best_n = cand, len(problems)
            if usable and not problems:
                break
            prompt = user + "\n\nYour previous draft had problems: " + "; ".join(problems[:4]) + \
                     ". Fix them: cite only valid evidence ids for the right side, copy numbers exactly from the cited evidence, and stay under 150 words."
        note = best

    if note is None:
        note, source = template_note(triage, inv), "template"
        tracer.event(AGENT, "guardrail", "LLM draft unavailable or invalid: using deterministic template note")

    tn = template_note(triage, inv)                  # blanks left by the cleaner are filled with plain facts
    for k in ("what_happened", "why_flagged"):
        if not note.get(k, "").strip():
            note[k] = tn[k]
    text = render(note)
    wc = word_count(text)
    while wc > MAX_WORDS and (note.get("inferences") or note["evidence_against"] or len(note["evidence_for"]) > 1):
        (note.get("inferences") or note["evidence_against"] or note["evidence_for"]).pop()   # last resort: trim bullets
        text = render(note); wc = word_count(text)
    out = dict(note_text=text, sections={k: note.get(k, []) for k in
                                         ("what_happened", "why_flagged", "evidence_for", "evidence_against", "inferences")},
               priority=triage["priority"], word_count=wc, source=source, executed=False, run_id=tracer.run_id)
    tracer.event(AGENT, "agent_output", f"note for human review, priority {triage['priority']}, {wc} words, source={source}",
                 executed=False)
    return out
