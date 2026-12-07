"""Rules-only baseline: score every transaction with the rule scorer (no agents, no LLM).
Run: python tests/rules_baseline.py   -> shows how the rules alone behave (the bar the agents must beat)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.common import query
from tools.rule_scorer import RULE_PARAMS
from tools.batch_scoring import score_all, network_counts_batch  # noqa: F401

if __name__ == "__main__":
    df = score_all()
    print("DECISION by true label (all", len(df), "txns):")
    print(pd.crosstab(df.label, df.decision).to_string(), "\n")
    for thr in (30, 70):
        fl = df.score >= thr if thr == 30 else df.score > thr
        tp = ((df.label == "fraud") & fl).sum()
        print(f"score {'>=' if thr==30 else '>'} {thr}: flagged {fl.sum():5d} | fraud caught {tp}/{(df.label=='fraud').sum()} "
              f"(recall {tp/(df.label=='fraud').sum():.0%}) | precision {tp/max(fl.sum(),1):.0%}")
    print("\nHow often does each rule fire on LEGIT vs FRAUD?")
    for rule in RULE_PARAMS:
        f = df.fired.str.contains(rule)
        print(f"  {rule:14s} legit {f[df.label=='legit'].mean():6.1%}   fraud {f[df.label=='fraud'].mean():6.1%}")
    tc = json.loads((Path(__file__).resolve().parent.parent / "data/test_cases.json").read_text())
    ids = {c["txn_id"]: c for c in tc}
    t = df[df.txn_id.isin(ids)].copy()
    t["case"] = t.txn_id.map(lambda x: ids[x]["case_id"]); t["expect"] = t.txn_id.map(lambda x: ids[x]["expected_outcome"])
    t["grp"] = t.txn_id.map(lambda x: ids[x]["group"])
    print("\nTEST CASES (rules only):")
    print(t.sort_values("case")[["case", "grp", "expect", "score", "decision", "fired"]].to_string(index=False))
