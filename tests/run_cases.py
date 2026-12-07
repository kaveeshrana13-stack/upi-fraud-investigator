"""Run the pipeline on the test cases and score the EVIDENCE it gives the human (there is no verdict to score).
Usage: python tests/run_cases.py [core|edge|adversarial|all]

Per case:
  fraud case  -> PASS if triage did not dismiss it AND the investigation surfaced >=1 fraud-supporting evidence item.
  legit case  -> PASS if triage dismissed it, OR the investigation surfaced >=1 legit-supporting evidence item
                 (the human can see why it may be genuine).
Also reported: triage precision/recall, verifier failures, and how often legit cases look fraud-heavy to the human.
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.graph import run_case

ROOT = Path(__file__).resolve().parent.parent
group = sys.argv[1] if len(sys.argv) > 1 else "all"
cases = [c for c in json.loads((ROOT / "data/test_cases.json").read_text()) if group == "all" or c["group"] == group]
rows, t0 = [], time.time()
for c in cases:
    r = run_case(c["txn_id"])
    dismissed = r["status"] == "dismissed"
    ev = (r["investigation"] or {}).get("evidence", [])
    nf, nl = sum(e["supports"] == "fraud" for e in ev), sum(e["supports"] == "legit" for e in ev)
    fraud = c["expected_outcome"] == "fraud"
    good = (not dismissed and nf >= 1) if fraud else (dismissed or nl >= 1)
    fam = (r["investigation"] or {})
    heavy = (not dismissed) and len(fam.get("fraud_signal_families", [])) > len(fam.get("legit_signal_families", []))
    rows.append(dict(case=c["case_id"], group=c["group"], truth=c["expected_outcome"], triage=r["triage"]["decision"],
                     priority=r["triage"]["priority"], fraud_ev=nf, legit_ev=nl, good=good, fraud_heavy=heavy,
                     verified=r["verification"]["passed"]))
    print(f"{c['case_id']:5} {c['group'][:4]} truth={c['expected_outcome']:5} triage={r['triage']['decision'][:4]} "
          f"fraud_ev={nf} legit_ev={nl} verified={r['verification']['passed']!s:5} {'OK' if good else 'WRONG'}", flush=True)
for g in sorted({r["group"] for r in rows}):
    rs = [r for r in rows if r["group"] == g]
    print(f"{g:12s} {sum(r['good'] for r in rs)}/{len(rs)} pass")
tp = sum(r["truth"] == "fraud" and r["triage"] != "DISMISS" for r in rows)
fn = sum(r["truth"] == "fraud" and r["triage"] == "DISMISS" for r in rows)
fp = sum(r["truth"] == "legit" and r["triage"] != "DISMISS" for r in rows)
print(f"TRIAGE  recall {tp}/{tp + fn} fraud cases sent to a human | precision {tp}/{tp + fp} of alerts sent were fraud")
lg = [r for r in rows if r["truth"] == "legit" and r["triage"] != "DISMISS"]
print(f"LEGIT cases reaching a human: {len(lg)}; of those, fraud-heavy evidence (looks fraudulent to the human): {sum(r['fraud_heavy'] for r in lg)}")
print(f"ALL {sum(r['good'] for r in rows)}/{len(rows)} in {time.time() - t0:.0f}s | verifier failures: {sum(not r['verified'] for r in rows)}")
json.dump(rows, open(ROOT / "logs/last_run.json", "w"), indent=1)
