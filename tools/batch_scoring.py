"""Vectorised scoring of every transaction (same definitions as tools.rule_scorer; checked against it in tests)."""
import numpy as np

from tools.common import query
from tools.rule_scorer import RULE_PARAMS, score_row


def network_counts_batch(df):
    """Vectorised version of tools.rule_scorer.network_counts (same definitions; checked against it in tests)."""
    n60 = np.zeros(len(df), int); n72 = np.zeros(len(df), int); rs = np.zeros(len(df), int)
    m60, m72 = np.timedelta64(60, "m"), np.timedelta64(72, "h")
    first = df[(df.receiver_type == "person") & (df.is_first_txn_with_receiver == 1)]
    fidx = first.groupby("sender_id").indices
    ft = {k: first.ts.values[v] for k, v in fidx.items()}
    for sid, idx in df.groupby("sender_id").indices.items():
        if sid not in ft:
            continue
        t, f = df.ts.values[idx], ft[sid]
        n60[idx] = np.searchsorted(f, t, "right") - np.searchsorted(f, t - m60, "right")
        n72[idx] = np.searchsorted(f, t, "right") - np.searchsorted(f, t - m72, "right")
    person = df[df.receiver_type == "person"].sort_values("ts")
    for rid, idx in person.groupby("receiver_id").indices.items():
        sub = person.iloc[idx]; ts, snd, orig = sub.ts.values, sub.sender_id.values, sub.index.values
        for i in range(len(sub)):
            lo = np.searchsorted(ts, ts[i] - m60, "right"); hi = np.searchsorted(ts, ts[i], "right")
            rs[orig[i]] = len(set(snd[lo:hi]))
    return [dict(new_person_60min=int(a), new_person_72h=int(b), receiver_senders_60min=int(c)) for a, b, c in zip(n60, n72, rs)]


def score_all():
    df = query("SELECT * FROM transactions ORDER BY sender_id, timestamp").reset_index(drop=True)
    w = RULE_PARAMS["velocity"]["window_minutes"]
    vel = np.zeros(len(df), dtype=int)
    for _, idx in df.groupby("sender_id").indices.items():
        t = df.ts.values[idx]
        left = np.searchsorted(t, t - np.timedelta64(w, "m"), side="right")
        vel[idx] = np.arange(1, len(idx) + 1) - left
    nf = network_counts_batch(df)
    sc = [score_row(r, v, n) for r, v, n in zip(df.to_dict("records"), vel, nf)]
    df["score"] = [s["risk_score"] for s in sc]
    df["decision"] = [s["decision"] for s in sc]
    df["fired"] = [",".join(r["rule"] for r in s["rules"] if r["fired"]) for s in sc]
    return df
