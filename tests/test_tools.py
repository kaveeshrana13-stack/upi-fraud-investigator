"""Tool tests: facts must match the synthetic data, never see the future, and say 'no data found' when empty."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import TOOLS  # noqa: E402
from tools.common import query  # noqa: E402

CASES = {c["case_id"]: c for c in json.loads((Path(__file__).parent.parent / "data/test_cases.json").read_text())}


def row(case):
    return query("SELECT * FROM transactions WHERE txn_id=?", (CASES[case]["txn_id"],)).iloc[0]


def fx(res, finding_part):
    """Value of the first fact whose finding contains the text."""
    for f in res["facts"]:
        if finding_part in f["finding"]:
            return f["value"]
    raise AssertionError(f"no fact containing {finding_part!r}")


def test_every_tool_json_safe_on_every_case():
    for cid in CASES:
        r = row(cid)
        outs = [TOOLS["get_user_history"](r.sender_id, r.timestamp),
                TOOLS["get_device_history"](r.sender_device_id, r.timestamp),
                TOOLS["get_receiver_history"](r.receiver_id, r.timestamp, r.sender_id),
                TOOLS["get_velocity"](r.sender_id, r.timestamp),
                TOOLS["get_beneficiary_graph"](r.sender_id, r.timestamp),
                TOOLS["get_merchant_profile"](r.receiver_id, r.timestamp)]
        json.dumps(outs)
        assert all({"tool", "found", "summary", "facts"} <= set(o) for o in outs)


def test_no_data_is_explicit():
    assert TOOLS["get_user_history"]("USER_DOES_NOT_EXIST", "2026-11-10 10:00:00")["summary"].startswith("no data found")
    assert TOOLS["get_device_history"]("DEVICE_999999", "2026-11-10 10:00:00")["found"] is False
    assert TOOLS["get_merchant_profile"]("USER_001", "2026-11-10 10:00:00")["found"] is False  # person, not a merchant


def test_as_of_hides_the_future():
    # TC01: 6th txn of the burst is flagged; only 4 txns existed 4 minutes in
    r = row("TC01")
    assert fx(TOOLS["get_velocity"](r.sender_id, r.timestamp), "txns in last 10 min") == 6
    early = (r.ts - __import__("pandas").Timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S")
    assert fx(TOOLS["get_velocity"](r.sender_id, early), "txns in last 10 min") < 6
    # a user's history before they existed in the data -> no data
    assert TOOLS["get_user_history"](r.sender_id, "2026-10-24 00:00:00")["found"] is False


def test_velocity_burst_tc01():
    r = row("TC01")
    v = TOOLS["get_velocity"](r.sender_id, r.timestamp)
    assert v["data"]["count"] == 6 and v["data"]["amounts"] == sorted(v["data"]["amounts"]) and v["data"]["new_receivers"] == 6


def test_device_tc02_new_and_tc32_shared_old():
    d = row("TC02"); assert TOOLS["get_device_history"](d.sender_device_id, d.timestamp)["data"]["age_days"] < 1
    f = row("TC32"); h = TOOLS["get_device_history"](f.sender_device_id, f.timestamp)["data"]
    assert len(h["distinct_senders"]) == 2 and h["age_days"] > 365 and h["accounts_with_a_previous_device"] == 0
    k = row("TC28"); h = TOOLS["get_device_history"](k.sender_device_id, k.timestamp)["data"]
    assert len(h["distinct_senders"]) >= 3 and h["age_days"] < 1 and h["accounts_with_a_previous_device"] >= 3


def test_receiver_sequence_tc25_tc34():
    r = row("TC25"); h = TOOLS["get_receiver_history"](r.receiver_id, r.timestamp, r.sender_id)["data"]
    assert h["prior_payments_from_sender"] == 2 and h["escalation_vs_last_payment"] > 1000
    r = row("TC34"); h = TOOLS["get_receiver_history"](r.receiver_id, r.timestamp, r.sender_id)["data"]
    assert [p["amount"] for p in h["sender_to_receiver_sequence"]] == [50, 120, 300, 60000]


def test_graph_metrics_separate_fraud_from_legit_lookalikes():
    def m(c):
        r = row(c); return TOOLS["get_beneficiary_graph"](r.sender_id, r.timestamp)["data"]["metrics"]
    # fraud: many FIRST-TIME person receivers / big inbound crowd
    for c in ("TC01", "TC04", "TC07", "TC29"):
        assert m(c)["fan_out"]["first_time_person_receivers_72h"] >= 5, c
    assert m("TC03")["fan_in"][0]["distinct_senders_60min"] >= 5 and m("TC03")["fan_in"][0]["first_time_fraction"] > 0.8
    # legit lookalikes: no first-time person receivers piling up, fan-in crowd is known contacts
    for c in ("TC18", "TC19", "TC20", "TC24", "TC17", "TC10", "TC32"):
        assert m(c)["fan_out"]["first_time_person_receivers_72h"] <= 3, c
    assert m("TC19")["fan_in"][0]["first_time_fraction"] < 0.5          # friends repaying: known senders
    assert m("TC37")["pass_through"]["ratio"] >= 0.9                    # visible even though fan-out is only 3
    assert m("TC37")["fan_out"]["first_time_person_receivers_72h"] <= 4


def test_tools_return_no_verdict_flags():
    import re
    r = row("TC03")
    for name, args in [("get_beneficiary_graph", (r.sender_id, r.timestamp)),
                       ("get_velocity", (r.sender_id, r.timestamp)),
                       ("get_merchant_profile", (r.receiver_id, r.timestamp))]:
        blob = json.dumps(TOOLS[name](*args)).lower()
        assert not re.search(r"meets_|pattern|high_risk|suspicious|fraud", blob), name


def test_payroll_vs_person_credit_tc12_tc37():
    r = row("TC12"); u = TOOLS["get_user_history"](r.sender_id, r.timestamp)["data"]
    assert u["recent_credits"][-1]["category"] == "payroll"
    r = row("TC37"); u = TOOLS["get_user_history"](r.sender_id, r.timestamp)["data"]
    assert u["recent_credits"][-1]["category"] == "p2p" and u["outflow_to_inflow_ratio"] > 0.9


def test_merchant_profile_new_vs_spike():
    for c in ("TC05", "TC26", "TC30", "TC33", "TC35"):
        r = row(c); assert TOOLS["get_merchant_profile"](r.receiver_id, r.timestamp)["data"]["age_days"] < 7, c
    r = row("TC36"); m = TOOLS["get_merchant_profile"](r.receiver_id, r.timestamp)["data"]
    assert m["age_days"] > 365 and m["ticket_ratio_recent_vs_baseline"] > 10          # old merchant, huge spike
    r = row("TC21"); assert TOOLS["get_merchant_profile"](r.receiver_id, r.timestamp)["data"]["age_days"] > 365


def test_tools_are_read_only():
    from tools.common import connect
    con = connect()
    with pytest.raises(Exception):
        con.execute("DELETE FROM transactions")
    con.close()
