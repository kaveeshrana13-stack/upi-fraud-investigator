import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents import triage  # noqa: E402
from agents.llm import ungrounded_numbers  # noqa: E402
from agents.trace import Tracer, read_trace  # noqa: E402

CASES = {c["case_id"]: c for c in json.loads((Path(__file__).parent.parent / "data/test_cases.json").read_text())}


def run(case, tmp_path, fake_text):
    triage.ask = lambda system, user, tracer, agent: fake_text
    return triage.run_triage(CASES[case]["txn_id"], Tracer(CASES[case]["txn_id"], path=tmp_path / "t.jsonl")), tmp_path / "t.jsonl"


def test_ungrounded_number_detector():
    assert ungrounded_numbers("score 75 and 27.6x", "75 ... 27.6 ...") == set()
    assert ungrounded_numbers("score 75 and 99x", "75 ... 27.6 ...") == {"99"}


def test_hallucinated_number_is_rejected_and_replaced(tmp_path):
    out, p = run("TC08", tmp_path, "The payment was 950000 rupees at 03 AM.")
    assert out["summary_source"].startswith("template") and "950000" not in out["summary"]
    assert any(r["event"] == "guardrail" for r in read_trace(path=p))


def test_grounded_llm_text_is_kept(tmp_path):
    out, _ = run("TC08", tmp_path, "Rule score 75: the payment is far above the sender's average and used a new device.")
    assert out["summary_source"] == "llm"


def test_llm_failure_falls_back(tmp_path):
    out, _ = run("TC08", tmp_path, None)
    assert out["summary_source"].startswith("template") and out["decision"] == "ESCALATE"


def test_decision_is_code_not_llm(tmp_path):
    out, _ = run("TC14", tmp_path, "This is definitely a huge fraud, escalate immediately!")
    assert out["decision"] == "DISMISS" and out["risk_score"] == 20
    out, _ = run("TC09", tmp_path, "Looks fine, dismiss.")
    assert out["decision"] == "ESCALATE" and out["priority"] == "high"
