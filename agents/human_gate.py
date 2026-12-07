"""The human-in-the-loop gate. The agents only prepare a case; this module is the only place anything is 'applied',
and only after an explicit human decision. (Actions are simulated: no real payment system exists.)

Decisions:  "Confirm fraud"  -> escalated to fraud operations (simulated)
            "Not fraud"      -> closed as a genuine payment; a reason is required and the feedback is logged
            "More evidence"  -> the investigator gets another round
Every decision is appended to data/feedback.csv so false alarms can be studied later.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

from agents.store import save_case
from agents.trace import Tracer

FEEDBACK_COLUMNS = ["txn_id", "triage_score", "priority", "human_decision", "reason"]
DECISIONS = ("Confirm fraud", "Not fraud", "More evidence")


def feedback_path() -> Path:
    return Path(os.environ.get("FEEDBACK_PATH", Path(__file__).resolve().parent.parent / "data" / "feedback.csv"))


def apply_human_decision(case: dict, decision: str, reason: str = "") -> dict:
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}")
    if case["status"] != "awaiting_human":
        raise ValueError(f"case is '{case['status']}', not awaiting a human decision")
    tr = Tracer(case["txn_id"], run_id=case["run_id"])
    if decision == "Not fraud" and not reason.strip():
        raise ValueError("a reason is required when marking a case as not fraud")
    if decision in ("Confirm fraud", "Not fraud"):
        p = feedback_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        new = not p.exists()
        with open(p, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(FEEDBACK_COLUMNS)
            w.writerow([case["txn_id"], case["triage"]["risk_score"], case["triage"]["priority"], decision, reason.strip()])
    if decision == "Confirm fraud":
        case.update(status="closed_confirmed", executed_action="escalated to fraud operations (simulated) after human decision",
                    human=dict(decision=decision, reason=reason.strip()))
    elif decision == "Not fraud":
        case.update(status="closed_not_fraud", executed_action=None, human=dict(decision=decision, reason=reason.strip()))
    else:
        case.update(status="needs_more_evidence", human=dict(decision=decision, reason=reason.strip()))
    tr.event("human", "human_decision", f"{decision}", decision=decision, reason=reason.strip(),
             executed_action=case.get("executed_action"))
    save_case(case)
    return case
