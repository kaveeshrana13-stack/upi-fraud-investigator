"""The six investigator tools. Real Python over SQLite / NetworkX - the LLM never guesses these.

Every tool takes `as_of` (the flagged txn's timestamp): rows later than that are invisible.
Every tool returns facts only; verdicts are the agents' job.
"""
from __future__ import annotations

import datetime as dt

import networkx as nx
import pandas as pd

from tools.common import (fact, human_age, no_data, query, result, s, to_dt)


# --------------------------------------------------------------------------
# 1. get_user_history
# --------------------------------------------------------------------------
def get_user_history(sender_id: str, as_of, days: int = 30) -> dict:
    """Baseline behaviour of a sender over the `days` before `as_of` (current txn excluded)."""
    args = dict(sender_id=sender_id, as_of=str(as_of), days=days)
    t = to_dt(as_of)
    lo = t - dt.timedelta(days=days)
    df = query("SELECT * FROM transactions WHERE sender_id=? AND timestamp>=? AND timestamp<? ORDER BY timestamp",
               (sender_id, s(lo), s(t)))
    credits = query("SELECT * FROM transactions WHERE receiver_id=? AND timestamp>=? AND timestamp<=? "
                    "ORDER BY timestamp", (sender_id, s(lo), s(t)))
    if df.empty and credits.empty:
        return no_data("get_user_history", args, f"no prior transactions for {sender_id} in the last {days} days")

    facts, data = [], {}
    n = len(df)
    data["n_prior_txns"] = n
    facts.append(fact(f"prior transactions in last {days} days", n))
    if n:
        home = df.location_city.mode()[0]
        data.update(avg_amount=df.amount_inr.mean(), median_amount=df.amount_inr.median(),
                    max_amount=df.amount_inr.max(), home_city=home,
                    city_counts=df.location_city.value_counts().to_dict(),
                    device_counts=df.sender_device_id.value_counts().to_dict(),
                    category_counts=df.merchant_category.value_counts().to_dict(),
                    distinct_receivers=df.receiver_id.nunique(),
                    first_time_receiver_pct=round(100 * df.is_first_txn_with_receiver.mean(), 1))
        night = df[df.hour_of_day < 6]
        data["night_txns_0_to_6am"] = len(night)
        data["night_receivers"] = night.receiver_id.value_counts().head(3).to_dict()
        data["recent_txns"] = [dict(txn_id=r.txn_id, ts=r.timestamp, receiver=r.receiver_id, amount=r.amount_inr,
                                    city=r.location_city, device=r.sender_device_id, category=r.merchant_category)
                               for r in df.tail(8).itertuples()]
        # sequence of travel-type spending (e.g. a flight ticket explaining a later city change)
        trav = df[df.merchant_category == "travel"]
        data["travel_txns"] = [dict(ts=r.timestamp, amount=r.amount_inr, city=r.location_city)
                               for r in trav.tail(3).itertuples()]
        facts += [
            fact("average amount (INR)", round(df.amount_inr.mean(), 2)),
            fact("median amount (INR)", round(df.amount_inr.median(), 2)),
            fact("largest prior amount (INR)", int(df.amount_inr.max())),
            fact("home city (most common)", home),
            fact("cities used", data["city_counts"]),
            fact("devices used (txn counts)", data["device_counts"]),
            fact("spending categories (txn counts)", data["category_counts"]),
            fact("distinct receivers", data["distinct_receivers"]),
            fact("% of prior txns that were first-time receivers", data["first_time_receiver_pct"]),
            fact("prior txns between 00:00-06:00", len(night)),
        ]
        if len(night):
            facts.append(fact("receivers of those night txns (counts)", data["night_receivers"]))
        if len(trav):
            facts.append(fact("recent travel-category payments", data["travel_txns"]))
    else:
        facts.append(fact("sender has no outgoing history", NO_DATA))

    # money in vs money out in the 24h up to and including the current txn (pass-through / mule signal)
    day = t - dt.timedelta(hours=24)
    cr24 = credits[credits.ts > day]
    out24 = query("SELECT amount_inr FROM transactions WHERE sender_id=? AND timestamp>? AND timestamp<=?",
                  (sender_id, s(day), s(t)))
    if len(credits):
        data["recent_credits"] = [dict(ts=r.timestamp, from_id=r.sender_id, amount=r.amount_inr, category=r.merchant_category)
                                  for r in credits.tail(5).itertuples()]
        facts.append(fact("credits received in window (latest 5)", data["recent_credits"]))
    inflow, outflow = int(cr24.amount_inr.sum()), int(out24.amount_inr.sum())
    data.update(inflow_24h=inflow, outflow_24h_incl_current=outflow)
    facts.append(fact("money received in last 24h (INR)", inflow))
    facts.append(fact("money sent in last 24h incl. current txn (INR)", outflow))
    if inflow > 0:
        data["outflow_to_inflow_ratio"] = round(outflow / inflow, 2)
        facts.append(fact("sent / received ratio (last 24h)", data["outflow_to_inflow_ratio"]))
    summary = (f"{sender_id}: {n} prior txns in {days}d" +
               (f", avg INR {df.amount_inr.mean():.0f}, home city {data['home_city']}" if n else "") +
               (f", received INR {inflow} in last 24h" if inflow else ""))
    return result("get_user_history", args, True, summary, facts, data)


# --------------------------------------------------------------------------
# 2. get_device_history
# --------------------------------------------------------------------------
def get_device_history(device_id: str, as_of) -> dict:
    """Age of a device and which accounts have used it, as of `as_of`."""
    args = dict(device_id=device_id, as_of=str(as_of))
    t = to_dt(as_of)
    reg = query("SELECT * FROM devices WHERE device_id=?", (device_id,))
    if reg.empty:
        return no_data("get_device_history", args, f"device {device_id} not in registry")
    reg_at = to_dt(reg.registered_at[0])
    df = query("SELECT * FROM transactions WHERE sender_device_id=? AND timestamp<=? ORDER BY timestamp",
               (device_id, s(t)))
    age = t - reg_at
    data = dict(registered_at=s(reg_at), age_days=round(age.total_seconds() / 86400, 2), n_txns=len(df))
    facts = [fact("device registered at", s(reg_at)), fact("device age at this txn", human_age(age)),
             fact("txns made from this device so far", len(df))]
    if len(df):
        per = df.sender_id.value_counts()
        data.update(distinct_senders=per.to_dict(), cities=df.location_city.value_counts().to_dict(),
                    distinct_receivers=df.receiver_id.nunique(), total_amount=int(df.amount_inr.sum()),
                    first_use=df.timestamp.iloc[0],
                    txns_last_24h=int((df.ts > t - dt.timedelta(hours=24)).sum()))
        # for each account on this device: had it used a DIFFERENT, older device before this one existed?
        older = 0
        for sid in per.index:
            prev = query("SELECT 1 FROM transactions WHERE sender_id=? AND sender_device_id<>? AND timestamp<? LIMIT 1",
                         (sid, device_id, s(reg_at)))
            older += int(not prev.empty)
        data["accounts_with_a_previous_device"] = older
        facts += [fact("distinct accounts using this device", len(per)),
                  fact("txn counts per account", per.to_dict()),
                  fact("accounts on this device that previously used a different device", older),
                  fact("cities used from this device", data["cities"]),
                  fact("distinct receivers paid from this device", data["distinct_receivers"]),
                  fact("total amount sent from this device (INR)", data["total_amount"]),
                  fact("txns from this device in last 24h", data["txns_last_24h"])]
    summary = f"{device_id}: age {human_age(age)}, {len(df)} txns, {df.sender_id.nunique() if len(df) else 0} account(s)"
    return result("get_device_history", args, True, summary, facts, data)


# --------------------------------------------------------------------------
# 3. get_receiver_history
# --------------------------------------------------------------------------
def get_receiver_history(receiver_id: str, as_of, sender_id: str | None = None) -> dict:
    """Who has paid this receiver, how recently, and (if sender_id given) the sender's own payment sequence to it."""
    args = dict(receiver_id=receiver_id, as_of=str(as_of), sender_id=sender_id)
    t = to_dt(as_of)
    df = query("SELECT * FROM transactions WHERE receiver_id=? AND timestamp<=? ORDER BY timestamp",
               (receiver_id, s(t)))
    if df.empty:
        return no_data("get_receiver_history", args, f"no payments received by {receiver_id} up to {s(t)}")
    data = dict(receiver_type=df.receiver_type.iloc[0], category=df.merchant_category.iloc[0],
                n_inbound=len(df), distinct_senders=df.sender_id.nunique(), first_seen=df.timestamp.iloc[0],
                total_received=int(df.amount_inr.sum()), avg_received=df.amount_inr.mean())
    h1, h72 = df[df.ts > t - dt.timedelta(hours=1)], df[df.ts > t - dt.timedelta(hours=72)]
    data.update(distinct_senders_last_60min=h1.sender_id.nunique(), distinct_senders_last_72h=h72.sender_id.nunique(),
                inbound_last_72h=[dict(ts=r.timestamp, sender=r.sender_id, amount=r.amount_inr) for r in h72.tail(12).itertuples()])
    facts = [fact("receiver type / category", f"{data['receiver_type']} / {data['category']}"),
             fact("first payment ever received (in data)", data["first_seen"]),
             fact("total inbound payments", data["n_inbound"]),
             fact("distinct senders ever", data["distinct_senders"]),
             fact("distinct senders in last 60 min", data["distinct_senders_last_60min"]),
             fact("distinct senders in last 72h", data["distinct_senders_last_72h"]),
             fact("total received (INR)", data["total_received"]),
             fact("average payment received (INR)", round(data["avg_received"], 2))]
    if sender_id:
        seq = df[df.sender_id == sender_id]
        prior = seq[seq.ts < t]
        data["sender_to_receiver_sequence"] = [dict(ts=r.timestamp, amount=r.amount_inr) for r in seq.itertuples()]
        data["prior_payments_from_sender"] = len(prior)
        facts.append(fact(f"payments from {sender_id} to this receiver up to now (ts, amount)",
                          [(r.timestamp, r.amount_inr) for r in seq.itertuples()]))
        facts.append(fact("number of EARLIER payments from this sender", len(prior)))
        if len(prior):
            cur = int(seq.amount_inr.iloc[-1])
            last = int(prior.amount_inr.iloc[-1])
            data["escalation_vs_last_payment"] = round(cur / max(last, 1), 1)
            data["smallest_prior_amount"] = int(prior.amount_inr.min())
            facts.append(fact("current amount / previous amount to this receiver", data["escalation_vs_last_payment"]))
            facts.append(fact("first-ever payment from this sender to this receiver", prior.timestamp.iloc[0]))
            facts.append(fact("amounts of earlier payments from this sender", [int(a) for a in prior.amount_inr]))
    # does the receiver immediately pass money on? (receiver acting as a sender in the last 24h)
    out = query("SELECT * FROM transactions WHERE sender_id=? AND timestamp>? AND timestamp<=?",
                (receiver_id, s(t - dt.timedelta(hours=24)), s(t)))
    if len(out):
        data["receiver_outflow_24h"] = int(out.amount_inr.sum())
        facts.append(fact("this receiver also SENT money out in last 24h (count, INR)",
                          (len(out), int(out.amount_inr.sum()))))
    return result("get_receiver_history", args, True,
                  f"{receiver_id}: {data['n_inbound']} inbound payments from {data['distinct_senders']} senders; "
                  f"{data['distinct_senders_last_60min']} sender(s) in last 60 min", facts, data)


# --------------------------------------------------------------------------
# 4. get_velocity
# --------------------------------------------------------------------------
def get_velocity(sender_id: str, as_of, window_minutes: int = 10) -> dict:
    """Burst statistics for a sender, windows end at `as_of` and INCLUDE the flagged txn."""
    args = dict(sender_id=sender_id, as_of=str(as_of), window_minutes=window_minutes)
    t = to_dt(as_of)
    df = query("SELECT * FROM transactions WHERE sender_id=? AND timestamp>? AND timestamp<=? ORDER BY timestamp",
               (sender_id, s(t - dt.timedelta(hours=72)), s(t)))
    if df.empty:
        return no_data("get_velocity", args, f"no transactions by {sender_id} in the 72h before {s(t)}")

    def window(minutes):
        w = df[df.ts > t - dt.timedelta(minutes=minutes)]
        return w

    w = window(window_minutes)
    amts = [int(a) for a in w.amount_inr]
    data = dict(window_minutes=window_minutes, count=len(w), total_amount=int(w.amount_inr.sum()), amounts=amts,
                distinct_receivers=w.receiver_id.nunique(),
                new_receivers=int(w.is_first_txn_with_receiver.sum()))
    facts = [fact(f"txns in last {window_minutes} min (incl. this one)", len(w)),
             fact(f"amounts in last {window_minutes} min, oldest first", amts),
             fact(f"total amount in last {window_minutes} min (INR)", data["total_amount"]),
             fact(f"distinct receivers in last {window_minutes} min", data["distinct_receivers"]),
             fact(f"first-time receivers in last {window_minutes} min", data["new_receivers"])]
    for label, mins in (("60 min", 60), ("24 h", 24 * 60), ("72 h", 72 * 60)):
        ww = window(mins)
        data[f"last_{label}"] = dict(count=len(ww), distinct_receivers=ww.receiver_id.nunique(),
                                     new_receivers=int(ww.is_first_txn_with_receiver.sum()),
                                     total_amount=int(ww.amount_inr.sum()))
        facts.append(fact(f"last {label}: txns / distinct receivers / first-time receivers / total INR",
                          (len(ww), ww.receiver_id.nunique(), int(ww.is_first_txn_with_receiver.sum()),
                           int(ww.amount_inr.sum()))))
    return result("get_velocity", args, True,
                  f"{sender_id}: {len(w)} txn(s) in {window_minutes} min, {data['new_receivers']} to new receivers",
                  facts, data)


# --------------------------------------------------------------------------
# 5. get_beneficiary_graph
# --------------------------------------------------------------------------
def _node_type(n: str) -> str:
    return "merchant" if n.startswith("MERCH_") else "payroll" if n.startswith("EMP_") else "person"


def build_beneficiary_graph(sender_id: str, as_of, depth: int = 2, lookback_hours: int = 72):
    """NetworkX DiGraph of counterparties within `depth` hops of sender in the lookback window."""
    t = to_dt(as_of)
    win = query("SELECT * FROM transactions WHERE timestamp>? AND timestamp<=?",
                (s(t - dt.timedelta(hours=lookback_hours)), s(t)))
    full = nx.DiGraph()
    for (a, b), g in win.groupby(["sender_id", "receiver_id"]):
        full.add_edge(a, b, n_txns=len(g), total=int(g.amount_inr.sum()), new_count=int(g.is_first_txn_with_receiver.sum()),
                      first_ts=g.timestamp.min(), last_ts=g.timestamp.max())
    if sender_id not in full:
        return nx.DiGraph(), win
    keep, frontier = {sender_id}, {sender_id}
    for hop in range(depth):
        nxt = set()
        for n in frontier:
            # at hop >= 1 only expand through persons and cap breadth, so popular merchants don't explode the graph
            if hop >= 1 and _node_type(n) != "person":
                continue
            nbrs = set(full.successors(n)) | set(full.predecessors(n))
            nbrs = set(sorted(nbrs, key=lambda m: -(full.get_edge_data(n, m) or full.get_edge_data(m, n))["total"])[:12])
            nxt |= nbrs
        keep |= nxt
        frontier = nxt
    sub = full.subgraph(keep).copy()
    for n in sub:
        sub.nodes[n]["kind"] = _node_type(n)
    return sub, win


def get_beneficiary_graph(sender_id: str, as_of, depth: int = 2, lookback_hours: int = 72) -> dict:
    """Counterparty graph around the sender plus fan-out / fan-in / pass-through METRICS.
    No pattern flags: the agent decides what the numbers mean."""
    args = dict(sender_id=sender_id, as_of=str(as_of), depth=depth, lookback_hours=lookback_hours)
    t = to_dt(as_of)
    G, win = build_beneficiary_graph(sender_id, as_of, depth, lookback_hours)
    if sender_id not in G:
        return no_data("get_beneficiary_graph", args, f"{sender_id} has no payments in the {lookback_hours}h before {s(t)}")
    h2 = win[win.ts > t - dt.timedelta(hours=2)]
    mine = win[win.sender_id == sender_id]

    metrics, facts = {}, []
    # ---- fan-out from the sender (person-to-person; paying many shops is ordinary shopping)
    mp = mine[mine.receiver_type == "person"]
    mp1 = mp[mp.ts > t - dt.timedelta(hours=1)]
    metrics["fan_out"] = dict(
        person_receivers_72h=mp.receiver_id.nunique(), person_receivers_60min=mp1.receiver_id.nunique(),
        first_time_person_receivers_72h=mp[mp.is_first_txn_with_receiver == 1].receiver_id.nunique(),
        first_time_person_receivers_60min=mp1[mp1.is_first_txn_with_receiver == 1].receiver_id.nunique())
    fo = metrics["fan_out"]
    facts += [fact("person receivers paid by sender (72h / last 60 min)", (fo["person_receivers_72h"], fo["person_receivers_60min"])),
              fact("of those, first-time person receivers (72h / last 60 min)",
                   (fo["first_time_person_receivers_72h"], fo["first_time_person_receivers_60min"]))]
    # ---- fan-in at the sender's receivers and at the sender itself (top 5 by recent crowd size)
    fan_in = []
    for r in set(mine.receiver_id) | {sender_id}:
        inb = win[win.receiver_id == r]
        others = inb[inb.sender_id != sender_id]
        if others.empty and r != sender_id:
            continue                                   # nobody else pays this node: no crowd to describe
        fan_in.append(dict(node=r, kind=_node_type(r),
                           distinct_senders_60min=inb[inb.ts > t - dt.timedelta(hours=1)].sender_id.nunique(),
                           distinct_senders_72h=inb.sender_id.nunique(),
                           first_time_fraction=round(float(inb.is_first_txn_with_receiver.mean()), 2),
                           total_amount=int(inb.amount_inr.sum())))
    fan_in = sorted(fan_in, key=lambda f: (-f["distinct_senders_60min"], -f["distinct_senders_72h"]))[:5]
    metrics["fan_in"] = fan_in
    for f in fan_in:
        facts.append(fact(f"inbound crowd at {f['node']} ({f['kind']}): distinct senders 60 min / 72h, share first-time, total INR",
                          (f["distinct_senders_60min"], f["distinct_senders_72h"], f["first_time_fraction"], f["total_amount"])))
    # ---- pass-through: money in vs money out in the last 2h
    infl = int(win[(win.receiver_id == sender_id) & (win.ts > t - dt.timedelta(hours=2))].amount_inr.sum())
    outf = int(h2[h2.sender_id == sender_id].amount_inr.sum())
    metrics["pass_through"] = dict(inflow_2h=infl, outflow_2h=outf, ratio=round(outf / infl, 2) if infl else None)
    facts.append(fact("sender's money in vs money out in last 2h (INR)", (infl, outf)))
    if infl:
        facts.append(fact("pass-through ratio (out / in, last 2h)", metrics["pass_through"]["ratio"]))
    data = dict(metrics=metrics, n_nodes=G.number_of_nodes(), n_edges=G.number_of_edges(),
                graph_json=nx.node_link_data(G, edges="edges"))
    facts.append(fact(f"graph size within depth {depth} (nodes, edges)", (G.number_of_nodes(), G.number_of_edges())))
    top = fan_in[0] if fan_in else None
    summary = (f"{sender_id}: {G.number_of_nodes()} nodes; {fo['person_receivers_72h']} person receivers in 72h "
               f"({fo['first_time_person_receivers_72h']} first-time)" +
               (f"; largest inbound crowd {top['distinct_senders_60min']} senders/60min at {top['node']}" if top else ""))
    return result("get_beneficiary_graph", args, True, summary, facts, data)


# --------------------------------------------------------------------------
# 6. get_merchant_profile
# --------------------------------------------------------------------------
def get_merchant_profile(receiver_id: str, as_of) -> dict:
    """Merchant age, volume and ticket size vs its own history. Persons have no merchant profile."""
    args = dict(receiver_id=receiver_id, as_of=str(as_of))
    t = to_dt(as_of)
    m = query("SELECT * FROM merchants WHERE merchant_id=?", (receiver_id,))
    if m.empty:
        return no_data("get_merchant_profile", args, f"{receiver_id} is not in the merchant registry (likely a person)")
    reg = to_dt(m.registered_at[0])
    age = t - reg
    df = query("SELECT * FROM transactions WHERE receiver_id=? AND timestamp<=? ORDER BY timestamp", (receiver_id, s(t)))
    data = dict(category=m.category[0], city=m.city[0], registered_at=s(reg), age_days=round(age.total_seconds() / 86400, 1),
                n_txns=len(df))
    facts = [fact("category", data["category"]), fact("registered at", s(reg)),
             fact("merchant age at this txn", human_age(age)),
             fact("total payments received so far (incl. this one)", len(df))]
    if len(df):
        r1 = df[df.ts > t - dt.timedelta(hours=1)]
        base = df[df.ts <= t - dt.timedelta(hours=24)]
        data.update(distinct_senders=df.sender_id.nunique(), distinct_senders_last_60min=r1.sender_id.nunique(),
                    txns_last_60min=len(r1), avg_ticket_last_60min=float(r1.amount_inr.mean()) if len(r1) else None)
        facts += [fact("distinct paying senders ever", data["distinct_senders"]),
                  fact("payments / distinct senders in last 60 min", (len(r1), r1.sender_id.nunique())),
                  fact("average ticket in last 60 min (INR)", round(float(r1.amount_inr.mean()), 2))]
        if len(base) >= 3:
            data["baseline_avg_ticket"] = float(base.amount_inr.mean())
            data["baseline_max_ticket"] = int(base.amount_inr.max())
            data["baseline_txn_count"] = len(base)
            data["ticket_ratio_recent_vs_baseline"] = round(data["avg_ticket_last_60min"] / data["baseline_avg_ticket"], 1)
            facts += [fact("baseline average ticket before last 24h (INR)", round(data["baseline_avg_ticket"], 2)),
                      fact("baseline largest ticket (INR)", data["baseline_max_ticket"]),
                      fact("recent average ticket / baseline average ticket", data["ticket_ratio_recent_vs_baseline"])]
        else:
            facts.append(fact("baseline ticket history before last 24h", f"{NO_DATA} (fewer than 3 earlier payments)"))
    return result("get_merchant_profile", args, True,
                  f"{receiver_id}: {data['category']}, age {human_age(age)}, {len(df)} payments", facts, data)


NO_DATA = "no data found"

TOOLS = {
    "get_user_history": get_user_history,
    "get_device_history": get_device_history,
    "get_receiver_history": get_receiver_history,
    "get_velocity": get_velocity,
    "get_beneficiary_graph": get_beneficiary_graph,
    "get_merchant_profile": get_merchant_profile,
}
