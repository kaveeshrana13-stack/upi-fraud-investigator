"""Rule scorer: the Triage agent's tool.

Additive points, capped at 100. This is the ONE place in the project where thresholds live; every number is a
named parameter below with the reason for it. They are illustrative values chosen for synthetic data,
not tuned on real traffic.

  score <  30  -> DISMISS
  30..70       -> INVESTIGATE
  score > 70   -> ESCALATE (priority HIGH)
"""
from __future__ import annotations

import datetime as dt

from tools.common import fact, no_data, query, result, s as ts_str, to_dt
from tools.investigation_tools import get_velocity

# ---- parameters (each rule: tiers are (min_value, points), highest tier first) ----------------------
RULE_PARAMS = {
    "velocity": dict(window_minutes=10, tiers=[(5, 25), (3, 15)],
                     why="5+ txns in 10 min is the burst pattern; 3-4 is unusual but happens (e.g. street fair)"),
    "amount_vs_avg": dict(tiers=[(10, 30), (5, 22), (3, 15)],
                          why="amount as a multiple of the sender's own 30-day average; 3x is the spec's 'high value' line"),
    "new_device": dict(max_age_days=3, points=20,
                       why="device under 3 days old; new phones are legit, so weight stays below amount"),
    "odd_hour": dict(hours=(0, 1, 2, 3, 4, 5), points=15,
                     why="midnight-6am; many legit habits exist, so lowest of the four spec rules"),
    "new_receiver": dict(points=10,
                         why="first payment to this receiver; very common for legit users, so small weight"),
    # Added after the rules-only baseline showed structure-based fraud (fan-in, structuring, slow-burn) scored
    # ~25 and was dismissed before the Investigator could see it. Cheap network counts, no graph traversal.
    "network_burst": dict(high_points=20, low_points=10,
                          high=dict(new_person_60min=4, receiver_senders_60min=4, new_person_72h=5),
                          low=dict(new_person_60min=3, receiver_senders_60min=3),
                          why="many first-time person receivers (fan-out / slow-burn) or many distinct senders "
                              "into one person receiver (fan-in); legit users rarely exceed 3 new payees in 72h"),
}
MAX_SCORE = 100
TRIAGE = dict(dismiss_below=30, escalate_above=70)   # from the project spec


def triage_decision(score: float) -> dict:
    if score < TRIAGE["dismiss_below"]:
        return dict(decision="DISMISS", priority="none")
    if score > TRIAGE["escalate_above"]:
        return dict(decision="ESCALATE", priority="high")
    return dict(decision="INVESTIGATE", priority="normal")


def network_counts(sender_id: str, receiver_id: str, receiver_type: str, as_of) -> dict:
    """Cheap network counts for the network_burst rule (windows end at as_of and include the txn itself)."""
    t = to_dt(as_of)
    mine = query("SELECT receiver_id, timestamp FROM transactions WHERE sender_id=? AND receiver_type='person' "
                 "AND is_first_txn_with_receiver=1 AND timestamp>? AND timestamp<=?",
                 (sender_id, ts_str(t - dt.timedelta(hours=72)), ts_str(t)))
    n72 = mine.receiver_id.nunique()
    n60 = mine[mine.ts > t - dt.timedelta(minutes=60)].receiver_id.nunique() if len(mine) else 0
    senders = 0
    if receiver_type == "person":
        inb = query("SELECT DISTINCT sender_id FROM transactions WHERE receiver_id=? AND timestamp>? AND timestamp<=?",
                    (receiver_id, ts_str(t - dt.timedelta(minutes=60)), ts_str(t)))
        senders = len(inb)
    return dict(new_person_60min=n60, new_person_72h=n72, receiver_senders_60min=senders)


def _tier(value, tiers):
    for floor, pts in tiers:
        if value >= floor:
            return floor, pts
    return None, 0


def score_row(row, velocity_count: int, network: dict | None = None) -> dict:
    """Pure function: score one transaction from its stored features, 10-minute velocity count and network counts."""
    network = network or dict(new_person_60min=0, new_person_72h=0, receiver_senders_60min=0)
    rules = []
    p = RULE_PARAMS["velocity"]
    floor, pts = _tier(velocity_count, p["tiers"])
    rules.append(dict(rule="velocity", fired=pts > 0, points=pts, value=velocity_count,
                      detail=f"{velocity_count} txn(s) by this sender in the last {p['window_minutes']} min"
                             + (f" (tier >= {floor})" if pts else "")))
    p = RULE_PARAMS["amount_vs_avg"]
    avg = float(row["sender_avg_amount_30d"])
    ratio = float(row["amount_inr"]) / avg if avg > 0 else 0.0
    floor, pts = _tier(ratio, p["tiers"])
    rules.append(dict(rule="amount_vs_avg", fired=pts > 0, points=pts, value=round(ratio, 1),
                      detail=f"INR {int(row['amount_inr'])} is {ratio:.1f}x the sender's 30-day average of INR {avg:.0f}"
                             + (f" (tier >= {floor}x)" if pts else "")))
    p = RULE_PARAMS["new_device"]
    age = int(row["device_age_days"])
    fired = age < p["max_age_days"]
    rules.append(dict(rule="new_device", fired=fired, points=p["points"] if fired else 0, value=age,
                      detail=f"device {row['sender_device_id']} is {age} day(s) old (limit < {p['max_age_days']} days)"))
    p = RULE_PARAMS["odd_hour"]
    hr = int(row["hour_of_day"])
    fired = hr in p["hours"]
    rules.append(dict(rule="odd_hour", fired=fired, points=p["points"] if fired else 0, value=hr,
                      detail=f"payment made at hour {hr:02d} (odd hours are 00-05)"))
    p = RULE_PARAMS["new_receiver"]
    fired = bool(row["is_first_txn_with_receiver"])
    rules.append(dict(rule="new_receiver", fired=fired, points=p["points"] if fired else 0, value=int(fired),
                      detail="first payment from this sender to this receiver" if fired
                      else "sender has paid this receiver before"))
    p = RULE_PARAMS["network_burst"]
    n60, n72, rs = network["new_person_60min"], network["new_person_72h"], network["receiver_senders_60min"]
    if n60 >= p["high"]["new_person_60min"] or rs >= p["high"]["receiver_senders_60min"] or n72 >= p["high"]["new_person_72h"]:
        pts, tier = p["high_points"], "high"
    elif n60 >= p["low"]["new_person_60min"] or rs >= p["low"]["receiver_senders_60min"]:
        pts, tier = p["low_points"], "low"
    else:
        pts, tier = 0, None
    rules.append(dict(rule="network_burst", fired=pts > 0, points=pts, value=max(n60, rs),
                      detail=f"{n60} first-time person receiver(s) paid in last 60 min, {n72} in last 72h; "
                             f"{rs} distinct sender(s) paying this receiver in last 60 min"
                             + (f" ({tier} tier)" if tier else "")))
    score = min(MAX_SCORE, sum(r["points"] for r in rules))
    return dict(risk_score=score, rules=rules, **triage_decision(score))


def rule_scorer(txn_id: str) -> dict:
    """Tool for the Triage agent: score a flagged transaction and say which rules fired, with numbers."""
    args = dict(txn_id=txn_id)
    df = query("SELECT * FROM transactions WHERE txn_id=?", (txn_id,))
    if df.empty:
        return no_data("rule_scorer", args, f"transaction {txn_id} not found")
    row = df.iloc[0]
    v = get_velocity(row.sender_id, row.timestamp, RULE_PARAMS["velocity"]["window_minutes"])
    vcount = v["data"]["count"] if v["found"] else 1
    net = network_counts(row.sender_id, row.receiver_id, row.receiver_type, row.timestamp)
    out = score_row(row, vcount, net)
    facts = [fact(f"rule fired: {r['rule']} (+{r['points']} pts)", r["detail"]) for r in out["rules"] if r["fired"]]
    facts += [fact(f"rule NOT fired: {r['rule']}", r["detail"]) for r in out["rules"] if not r["fired"]]
    facts.append(fact("total rule score (0-100)", out["risk_score"]))
    fired = [r["rule"] for r in out["rules"] if r["fired"]]
    summary = (f"{txn_id}: rule score {out['risk_score']}/100 -> {out['decision']}; fired: "
               + (", ".join(fired) if fired else "none"))
    return result("rule_scorer", args, True, summary, facts,
                  dict(txn=dict(sender_id=row.sender_id, receiver_id=row.receiver_id, amount_inr=int(row.amount_inr),
                                timestamp=row.timestamp, device_id=row.sender_device_id), **out))
