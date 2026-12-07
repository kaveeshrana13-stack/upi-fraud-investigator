"""Alert queue: all test-case transactions + the highest-scoring other alerts, scored by the rule scorer."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
QUEUE_CSV = ROOT / "logs" / "alert_queue.csv"
EXTRA_ALERTS = 30


def build_queue() -> pd.DataFrame:
    from tools.batch_scoring import score_all
    df = score_all()
    tc = {c["txn_id"]: c["case_id"] for c in json.loads((ROOT / "data/test_cases.json").read_text())}
    df["case"] = df.txn_id.map(tc).fillna("")
    extra = df[(df.case == "") & (df.score >= 30)].sample(EXTRA_ALERTS, random_state=7)
    q = pd.concat([df[df.case != ""], extra])[["txn_id", "case", "timestamp", "sender_id", "receiver_id", "amount_inr", "score", "decision"]]
    return q.sort_values("score", ascending=False).reset_index(drop=True)


def load_queue() -> pd.DataFrame:
    if not QUEUE_CSV.exists():
        QUEUE_CSV.parent.mkdir(exist_ok=True)
        build_queue().to_csv(QUEUE_CSV, index=False)
    return pd.read_csv(QUEUE_CSV)
