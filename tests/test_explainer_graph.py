import csv, json, os, sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents import explainer as ex, human_gate, graph, triage as tri_mod  # noqa: E402
from agents.evidence import family_of  # noqa: E402
from agents.trace import Tracer  # noqa: E402
from agents.verify import verify_note  # noqa: E402

CASES = {c["case_id"]: c for c in json.loads((Path(__file__).parent.parent / "data/test_cases.json").read_text())}


def E(i, supports, family, finding="f", value="v 5"):
    return dict(id=f"E{i}", supports=supports, family=family, finding=finding, value=value, tool="t", call_id="c", fact_index=0)


# ---- draft cleaning ------------------------------------------------------------------------
def test_clean_note_drops_bad_bullets():
    ev = [E(1, "fraud", "device", "device age", "0 days"), E(2, "legit", "behaviour", "home city", "Chennai")]
    raw = dict(what_happened="Payment of 28000 made.", why_flagged="New device.",
               evidence_for=["Device is 0 days old [E1]", "no citation here", "bad id [E9]",
                             "wrong side [E2]", "invented 777 days [E1]"],
               evidence_against=["Home city is Chennai [E2]"])
    out, problems = ex.clean_note(raw, ev, "amount 28000")
    assert out["evidence_for"] == ["Device is 0 days old [E1]"] and out["evidence_against"] == ["Home city is Chennai [E2]"]
    assert len(problems) == 4


def test_long_or_uncitable_llm_draft_falls_back_to_template(tmp_path):
    tr = Tracer("x", path=tmp_path / "t.jsonl"); tri_mod.ask = lambda *a, **k: None
    t = tri_mod.run_triage(CASES["TC02"]["txn_id"], tr)
    inv = dict(status="ok", evidence=[dict(id="E1", tool="get_device_history", call_id="c", fact_index=0, finding="device age",
                                           value="0.2 hours", supports="fraud", why="", family="device")], open_questions=[])
    junk = dict(what_happened="x", why_flagged="y", evidence_for=["nothing cited"], evidence_against=[])
    out = ex.run_explainer(t, inv, tr, writer=lambda s, u: junk)
    assert out["source"] == "template" and out["word_count"] <= 200


# ---- graph + human gate -------------------------------------------------------------------
@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("CASES_PATH", str(tmp_path / "cases.json"))
    monkeypatch.setenv("FEEDBACK_PATH", str(tmp_path / "feedback.csv"))
    tri_mod.ask = lambda *a, **k: None
    return tmp_path


def run_scripted(cid, tmp, two_families=False, inference=None):
    tr = Tracer(CASES[cid]["txn_id"], path=tmp / "t.jsonl")
    state = {}
    def loop(brief, tools, tracer):
        by = {t.name: t for t in tools}
        import re
        b = json.loads(re.search(r"given\): (\{.*?\})\n", brief).group(1))
        by["get_user_history"].invoke(dict(sender_id=b["sender_id"]))
        by["get_device_history"].invoke(dict(device_id=b["device_id"]))
        by["get_velocity"].invoke(dict(sender_id=b["sender_id"]))
    def extract(brief, text):
        ev = []
        for l in text.splitlines():
            pass
        import re
        cids = dict(re.findall(r"call_id=(\S+) tool=(\S+)", text)[::-1])
        out = []
        for cid_, tool in re.findall(r"call_id=(\S+) tool=(\S+)", text):
            if tool == "get_device_history": out.append(dict(call_id=cid_, fact_index=1, supports="fraud", why="device age"))
            if tool == "get_velocity" and two_families: out.append(dict(call_id=cid_, fact_index=0, supports="fraud", why="burst"))
        return dict(evidence=out, open_questions=["q?"])
    def writer(s, u):
        return dict(what_happened="A payment was made.", why_flagged="Looks risky.",
                    evidence_for=["Device is brand new [E1]"], evidence_against=[],
                    inferences=[inference] if inference else [])
    return graph.run_case(CASES[cid]["txn_id"], tracer=tr, writer=writer, loop_fn=loop, extract_fn=extract), tr


def test_dismissed_case_skips_investigator_and_agrees_with_triage(env):
    tr = Tracer(CASES["TC14"]["txn_id"], path=env / "t.jsonl")
    case = graph.run_case(CASES["TC14"]["txn_id"], tracer=tr)
    assert case["status"] == "dismissed" and case["investigation"] is None
    assert case["explanation"]["source"] == "triage_dismiss" and case["executed_action"] is None
    assert not any(json.loads(l)["agent"] == "investigator" for l in (env / "t.jsonl").read_text().splitlines())


def test_pipeline_never_executes_anything_only_human_can(env):
    case, tr = run_scripted("TC02", env)
    assert case["status"] == "awaiting_human" and case["executed_action"] is None and case["explanation"]["executed"] is False
    assert "recommendation" not in case["explanation"]                    # the agents give no verdict
    assert case["explanation"]["priority"] in ("normal", "high")
    assert case["verification"]["passed"], case["verification"]
    done = human_gate.apply_human_decision(case, "Confirm fraud")         # only a human decision applies anything
    assert done["status"] == "closed_confirmed" and "simulated" in done["executed_action"]


def test_not_fraud_requires_reason_and_every_decision_is_logged(env):
    case, _ = run_scripted("TC02", env)
    with pytest.raises(ValueError):
        human_gate.apply_human_decision(case, "Not fraud", reason="  ")
    human_gate.apply_human_decision(case, "Not fraud", reason="Customer confirmed the new phone")
    rows = list(csv.reader(open(env / "feedback.csv")))
    assert rows[0] == ["txn_id", "triage_score", "priority", "human_decision", "reason"]
    assert rows[1][0] == case["txn_id"] and rows[1][3] == "Not fraud" and rows[1][4].startswith("Customer")
    assert case["executed_action"] is None
    with pytest.raises(ValueError):                      # cannot decide twice
        human_gate.apply_human_decision(case, "Confirm fraud")


def test_verifier_catches_tampered_evidence(env):
    case, tr = run_scripted("TC02", env)
    assert verify_note(case["triage"], case["investigation"], case["explanation"], tr.path)["passed"]
    case["investigation"]["evidence"][0]["value"] = "99 days"          # tamper with the cited evidence
    v = verify_note(case["triage"], case["investigation"], case["explanation"], tr.path)
    assert not v["passed"] and any("trace" in c["name"] and not c["ok"] for c in v["checks"])


def test_inference_must_cite_evidence_and_may_not_invent_numbers():
    ev = [E(1, "legit", "context", "wedding season on this date", "Peak wedding season (2026-11-01 to 2026-12-15)"),
          E(2, "fraud", "behaviour", "amount", "INR 28000")]
    raw = dict(what_happened="x", why_flagged="y", evidence_for=["Large amount [E2]"], evidence_against=[],
               inferences=["Inference: jewellery during wedding season is plausible [E1][E2]", "Inference: no citation here",
                           "Inference: probably 9000 other users [E1]"])
    out, problems = ex.clean_note(raw, ev, "jewellery payment of 28000")
    assert out["inferences"] == ["Inference: jewellery during wedding season is plausible [E1][E2]"] and len(problems) == 2


def test_inference_is_checked_by_the_verifier_too(env):
    case, tr = run_scripted("TC02", env, inference="Inference: a brand-new device is a risk signal [E1]")
    assert case["explanation"]["sections"]["inferences"] and case["verification"]["passed"]
    case["explanation"]["sections"]["inferences"].append("Inference: made up without a citation")
    v = verify_note(case["triage"], case["investigation"], case["explanation"], tr.path)
    assert not v["passed"]


def test_structural_label_without_evidence_is_removed():
    ev = [E(1, "fraud", "behaviour", "rule fired: amount_vs_avg", "INR 28000 is 42.5x the average")]
    raw = dict(what_happened="A payment of 28000 was made.", why_flagged="A pass-through money pattern with 42.5x spend.",
               evidence_for=["Amount is 42.5x the average [E1]"], evidence_against=[])
    out, problems = ex.clean_note(raw, ev, "amount 28000")
    assert out["why_flagged"] == "" and any("pass-through" in p for p in problems)
    ev2 = [E(1, "fraud", "network", "pass-through ratio (out / in)", "0.98")]
    out2, _ = ex.clean_note(dict(raw, why_flagged="Money passes straight on: pass-through ratio 0.98."), ev2, "amount 28000")
    assert "pass-through" in out2["why_flagged"]          # allowed when the evidence itself shows it
