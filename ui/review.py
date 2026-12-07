"""Terminal human approver.

Shows the investigated alerts (ESCALATE / high priority first), each with the case note and evidence, and asks the
human to decide. The agents never act: only a typed decision here applies anything (and it is simulated).

    python ui/review.py                 # review the alert queue (cases are investigated on first view)
    python ui/review.py --case TC02     # review one test case
    python ui/review.py --limit 5
"""
from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.graph import deepen_case, run_case          # noqa: E402
from agents.human_gate import apply_human_decision      # noqa: E402
from agents.store import load_case                      # noqa: E402

SIDE = {"fraud": "FRAUD ", "legit": "LEGIT ", "neutral": "NEUTRAL"}


def render_case(case: dict) -> str:
    t, tri, inv, ex = case["triage"], case["triage"], case["investigation"], case["explanation"]
    tx = t["txn"]
    lines = ["=" * 78,
             f"{case['txn_id']}   priority: {tri['priority'].upper()}   triage score: {tri['risk_score']}/100 ({tri['decision']})",
             f"INR {tx['amount_inr']}  {tx['sender_id']} -> {tx['receiver_id']}  at {tx['timestamp']}",
             "Rules fired: " + "; ".join(r["detail"] for r in tri["rules"] if r["fired"]), "-" * 78]
    lines += [ex["note_text"].replace("**", ""), "-" * 78, "EVIDENCE (every item is copied from a logged tool output):"]
    for e in (inv or {}).get("evidence", []):
        v = e["value"] if isinstance(e["value"], str) else str(e["value"])
        lines.append(textwrap.fill(f"{e['id']} [{SIDE[e['supports']]}] {e['tool']} | {e['finding']}: {v[:160]}",
                                   width=100, subsequent_indent="      "))
    v = case.get("verification") or {}
    lines.append(f"Verifier: {'all checks passed' if v.get('passed') else 'FAILED - treat the note with care'}")
    if case.get("deepened"):
        lines.append(f"(extra evidence rounds so far: {case['deepened']})")
    return "\n".join(lines)


def review(txn_id: str) -> str:
    case = load_case(txn_id) or run_case(txn_id)
    if case["status"] == "dismissed":
        print(f"{txn_id}: dismissed at triage (score {case['triage']['risk_score']}), nothing to review.")
        return "dismissed"
    while case["status"] in ("awaiting_human", "needs_more_evidence"):
        if case["status"] == "needs_more_evidence":
            case["status"] = "awaiting_human"
        print(render_case(case))
        ans = input("\n[c] Confirm fraud   [n] Not fraud   [m] More evidence   [s] Skip   [q] Quit > ").strip().lower()
        if ans == "q":
            raise SystemExit(0)
        if ans == "s":
            return "skipped"
        try:
            if ans == "c":
                case = apply_human_decision(case, "Confirm fraud", input("Note (optional): "))
            elif ans == "n":
                case = apply_human_decision(case, "Not fraud", input("Reason (required): "))
            elif ans == "m":
                case = deepen_case(apply_human_decision(case, "More evidence"))
            else:
                print("Please type c, n, m, s or q.")
        except ValueError as e:
            print(f"! {e}")
    print(f"-> {case['status']}" + (f": {case['executed_action']}" if case.get("executed_action") else ""))
    return case["status"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", help="test case id such as TC02, or a txn id")
    ap.add_argument("--limit", type=int, default=10)
    a = ap.parse_args()
    if a.case:
        import json
        cases = {c["case_id"]: c["txn_id"] for c in json.loads((Path(__file__).resolve().parent.parent / "data/test_cases.json").read_text())}
        review(cases.get(a.case, a.case))
        return
    from ui.queue import load_queue
    q = load_queue()
    q = q[q.score >= 30].copy()
    q["rank"] = (q.score > 70).map({True: 0, False: 1})
    q = q.sort_values(["rank", "score"], ascending=[True, False]).head(a.limit)
    print(f"{len(q)} alerts to review ({int((q.score > 70).sum())} high priority). Highest priority first.")
    for r in q.itertuples():
        review(r.txn_id)


if __name__ == "__main__":
    main()
