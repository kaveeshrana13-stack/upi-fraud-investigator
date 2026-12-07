import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents import investigator as inv  # noqa: E402
from agents.evidence import Registry, resolve_evidence, independent_signals, family_of  # noqa: E402
from agents.trace import Tracer  # noqa: E402
from tools import TOOLS  # noqa: E402
from tools.common import query  # noqa: E402

CASES = {c["case_id"]: c for c in json.loads((Path(__file__).parent.parent / "data/test_cases.json").read_text())}


def _triage(cid, tr):
    from agents import triage
    triage.ask = lambda *a, **k: None          # no LLM: template summary
    return triage.run_triage(CASES[cid]["txn_id"], tr)


def _fake_loop(calls):
    """A scripted 'LLM' that calls the given (tool_name, args) pairs through the real wrappers."""
    def loop(brief, tools, tracer):
        by = {t.name: t for t in tools}
        for name, args in calls:
            by[name].invoke(args)
    return loop


def test_evidence_values_come_from_tool_output_not_llm(tmp_path):
    tr = Tracer("x", path=tmp_path / "t.jsonl")
    t = _triage("TC02", tr)
    row = query("SELECT * FROM transactions WHERE txn_id=?", (t["txn_id"],)).iloc[0]
    captured = {}

    def extract(brief, text):
        captured["text"] = text
        cid = [l.split()[0].split("=")[1] for l in text.splitlines() if l.startswith("call_id=") and "get_device_history" in l][0]
        return dict(evidence=[dict(call_id=cid, fact_index=1, supports="fraud", why="device is brand new"),
                              dict(call_id="nope-9", fact_index=0, supports="fraud", why="invented"),      # fake id
                              dict(call_id=cid, fact_index=99, supports="legit", why="bad index")],        # bad index
                    open_questions=[])
    out = inv.run_investigator(t, tr, loop_fn=_fake_loop([("get_device_history", dict(device_id=row.sender_device_id))]),
                               extract_fn=extract)
    assert len(out["evidence"]) == 1 and len(out["rejected"]) == 2
    e = out["evidence"][0]
    real = TOOLS["get_device_history"](row.sender_device_id, row.timestamp)["facts"][1]
    assert (e["finding"], e["value"]) == (real["finding"], real["value"])
    assert e["family"] == "device" and "device" in out["fraud_signal_families"]


def test_made_up_numbers_in_why_are_removed(tmp_path):
    tr = Tracer("x", path=tmp_path / "t.jsonl")
    t = _triage("TC02", tr)
    row = query("SELECT * FROM transactions WHERE txn_id=?", (t["txn_id"],)).iloc[0]

    def extract(brief, text):
        cid = [l.split()[0].split("=")[1] for l in text.splitlines() if l.startswith("call_id=") and "get_device_history" in l][0]
        return dict(evidence=[dict(call_id=cid, fact_index=1, supports="fraud", why="device is 48213 days old")])
    out = inv.run_investigator(t, tr, loop_fn=_fake_loop([("get_device_history", dict(device_id=row.sender_device_id))]),
                               extract_fn=extract)
    assert "removed" in out["evidence"][0]["why"] and out["rejected"]


def test_as_of_is_injected_by_code(tmp_path):
    tr = Tracer("x", path=tmp_path / "t.jsonl")
    t = _triage("TC01", tr)
    out = inv.run_investigator(t, tr, loop_fn=_fake_loop([("get_velocity", dict(sender_id=t["txn"]["sender_id"], window_minutes=10))]),
                               extract_fn=lambda b, text: dict(evidence=[]))
    recs = [r for r in json.loads("[" + ",".join((tmp_path / "t.jsonl").read_text().splitlines()) + "]") if r["tool"] == "get_velocity"]
    assert recs[0]["args"]["as_of"] == t["txn"]["timestamp"]


def test_tool_budget_and_duplicates(tmp_path):
    tr = Tracer("x", path=tmp_path / "t.jsonl")
    t = _triage("TC01", tr)
    sid = t["txn"]["sender_id"]
    calls = [("get_velocity", dict(sender_id=sid, window_minutes=m)) for m in range(1, 15)]
    out = inv.run_investigator(t, tr, loop_fn=_fake_loop(calls + [("get_velocity", dict(sender_id=sid, window_minutes=1))]),
                               extract_fn=lambda b, text: dict(evidence=[]))
    assert len(out["tools_called"]) == inv.MAX_TOOL_CALLS


def test_incomplete_when_llm_fails(tmp_path):
    tr = Tracer("x", path=tmp_path / "t.jsonl")
    t = _triage("TC01", tr)
    def boom(*a, **k): raise RuntimeError("quota")
    out = inv.run_investigator(t, tr, loop_fn=boom, extract_fn=boom)
    assert out["status"] == "incomplete" and out["evidence"] == []


def test_independent_signals_do_not_double_count_amount():
    ev = [dict(supports="fraud", family=family_of("rule_scorer", "rule fired: amount_vs_avg (+30 pts)")),
          dict(supports="fraud", family=family_of("get_user_history", "average amount")),
          dict(supports="fraud", family=family_of("get_calendar_context", "festival"))]
    assert independent_signals(ev, "fraud") == ["behaviour"]       # amount-vs-average and user history are one signal


def test_transient_errors_are_retried_but_real_errors_are_not():
    from agents.llm import with_retry
    calls = {"n": 0}
    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("503 UNAVAILABLE high demand")
        return "ok"
    assert with_retry(flaky, delays=(0, 0, 0)) == "ok" and calls["n"] == 3
    import pytest
    with pytest.raises(ValueError):
        with_retry(lambda: (_ for _ in ()).throw(ValueError("bad request")), delays=(0, 0))
