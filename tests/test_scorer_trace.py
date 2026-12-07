import json, os, sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tools.rule_scorer import rule_scorer, triage_decision, RULE_PARAMS  # noqa: E402
from tools.common import query  # noqa: E402
from agents.trace import Tracer, read_trace  # noqa: E402
import rules_baseline  # noqa: E402

CASES = {c["case_id"]: c for c in json.loads((Path(__file__).parent.parent / "data/test_cases.json").read_text())}


def test_triage_boundaries_follow_spec():
    assert triage_decision(29)["decision"] == "DISMISS"
    assert triage_decision(30)["decision"] == "INVESTIGATE"
    assert triage_decision(70)["decision"] == "INVESTIGATE"
    d = triage_decision(71); assert d["decision"] == "ESCALATE" and d["priority"] == "high"


def test_score_is_additive_and_capped_at_100():
    raw_max = (RULE_PARAMS["velocity"]["tiers"][0][1] + RULE_PARAMS["amount_vs_avg"]["tiers"][0][1]
               + RULE_PARAMS["new_device"]["points"] + RULE_PARAMS["odd_hour"]["points"]
               + RULE_PARAMS["new_receiver"]["points"] + RULE_PARAMS["network_burst"]["high_points"])
    assert raw_max > 100                       # rules can over-count, so the total is capped
    for cid in ("TC08", "TC01", "TC09"):
        out = rule_scorer(CASES[cid]["txn_id"])
        assert out["data"]["risk_score"] == min(100, sum(r["points"] for r in out["data"]["rules"]))
        assert out["data"]["risk_score"] <= 100


def test_structural_fraud_is_no_longer_dismissed_at_triage():
    for cid in ("TC03", "TC07", "TC29", "TC37"):
        out = rule_scorer(CASES[cid]["txn_id"])
        assert out["data"]["decision"] != "DISMISS", cid
        assert any(r["rule"] == "network_burst" and r["fired"] for r in out["data"]["rules"]) or cid == "TC37"


def test_legit_lookalikes_do_not_trip_network_rule_hard():
    for cid in ("TC18", "TC19", "TC20", "TC24", "TC17", "TC10", "TC32"):
        net = [r for r in rule_scorer(CASES[cid]["txn_id"])["data"]["rules"] if r["rule"] == "network_burst"][0]
        assert net["points"] < 20, cid


def test_fired_rules_state_numbers():
    out = rule_scorer(CASES["TC08"]["txn_id"])   # night + new device + new merchant + big amount
    fired = {f["finding"]: f["value"] for f in out["facts"] if f["finding"].startswith("rule fired")}
    assert any("odd_hour" in k for k in fired) and any("new_device" in k for k in fired)
    amt = [v for k, v in fired.items() if "amount_vs_avg" in k][0]
    assert "x the sender's 30-day average" in amt and "INR 22000" in amt


def test_unknown_txn_is_no_data():
    assert rule_scorer("TXN_999999")["found"] is False


def test_single_txn_scorer_matches_batch_scorer():
    df = rules_baseline.score_all().set_index("txn_id")
    ids = [c["txn_id"] for c in CASES.values()] + list(df.sample(40, random_state=1).index)
    for t in ids:
        assert rule_scorer(t)["data"]["risk_score"] == df.loc[t, "score"], t


def test_trace_logs_full_facts_and_unique_call_ids(tmp_path):
    p = tmp_path / "trace.jsonl"
    tr = Tracer("TXN_000001", path=p)
    tr.event("triage", "agent_start", "begin")
    out = rule_scorer(CASES["TC01"]["txn_id"])
    c1 = tr.tool_call("triage", "rule_scorer", {"txn_id": CASES["TC01"]["txn_id"]}, out)
    c2 = tr.tool_call("triage", "rule_scorer", {"txn_id": CASES["TC01"]["txn_id"]}, out)
    assert c1 != c2
    recs = read_trace(txn_id="TXN_000001", path=p)
    assert len(recs) == 3 and all({"ts", "run_id", "txn_id", "agent", "event"} <= set(r) for r in recs)
    call = [r for r in recs if r.get("call_id") == c1][0]
    assert call["tool"] == "rule_scorer" and call["facts"] == out["facts"] and call["summary"] == out["summary"]
    for line in p.read_text().splitlines():
        json.loads(line)
