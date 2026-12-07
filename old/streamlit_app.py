"""Case workbench.  Run:  streamlit run ui/app.py"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.graph import deepen_case, run_case  # noqa: E402
from agents.human_gate import apply_human_decision  # noqa: E402
from agents.store import load_all, save_case  # noqa: E402
from agents.trace import read_trace  # noqa: E402
from tools.investigation_tools import build_beneficiary_graph  # noqa: E402
from ui.queue import load_queue  # noqa: E402

st.set_page_config(page_title="UPI Fraud Investigator", page_icon="🛡️", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
.block-container{padding-top:1.2rem;padding-bottom:1rem;max-width:1700px}
h1{font-size:1.5rem!important;margin-bottom:0}
.badge{display:inline-block;padding:3px 10px;border-radius:12px;font-weight:600;font-size:.85rem;color:#fff}
.b-red{background:#d62728}.b-amber{background:#e08a00}.b-green{background:#2a9d4a}.b-grey{background:#6b7280}.b-blue{background:#2563eb}
.ev{border-left:4px solid #bbb;padding:4px 10px;margin:5px 0;background:#fafafa;border-radius:3px;font-size:.88rem;color:#222}
.ev.fraud{border-color:#d62728;background:#fdf1f1}.ev.legit{border-color:#2a9d4a;background:#eef8f1}.ev.neutral{border-color:#999}
.ev small{color:#666}
.note{background:#fffdf5;border:1px solid #e6dcae;border-radius:6px;padding:10px 14px;font-size:.92rem;color:#222}
.note *{color:#222}
</style>""", unsafe_allow_html=True)

STATUS = {"dismissed": "Dismissed", "awaiting_human": "Awaiting review", "closed_approved": "Approved",
          "closed_rejected": "Rejected", "needs_more_evidence": "More evidence"}
SIDE_ICON = {"fraud": "🔴", "legit": "🟢", "neutral": "⚪"}


def badge(text, cls):
    return f'<span class="badge {cls}">{text}</span>'


def rec_badge(rec):
    return badge(rec, {"BLOCK": "b-red", "HOLD": "b-amber", "ALLOW": "b-green"}[rec])


@st.cache_data
def queue():
    return load_queue()


def eval_stats():
    p = ROOT / "logs" / "last_run.json"
    if not p.exists():
        return None
    rows = json.loads(p.read_text())
    legit = [r for r in rows if r["truth"] == "legit"]
    fp = [r for r in legit if r["rec"] in ("HOLD", "BLOCK")]
    return len(fp), len(legit)


def draw_graph(case):
    t = case["triage"]["txn"]
    G, _ = build_beneficiary_graph(t["sender_id"], t["timestamp"], depth=2)
    if G.number_of_nodes() == 0:
        return None
    kind_col = {"merchant": "#b0b7c3", "person": "#9ecae1", "payroll": "#c7e9c0"}
    cols = ["#1f77b4" if n == t["sender_id"] else "#d62728" if n == t["receiver_id"] else kind_col.get(G.nodes[n].get("kind"), "#ccc") for n in G]
    size = [900 if n in (t["sender_id"], t["receiver_id"]) else 380 for n in G]
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    pos = nx.spring_layout(G, seed=4, k=1.0)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#999", alpha=.7, arrowsize=9, node_size=size)
    nx.draw_networkx_nodes(G, pos, node_color=cols, node_size=size, ax=ax, edgecolors="#333", linewidths=.6)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=5.5)
    ax.axis("off"); fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------- data
Q = queue()
cases = load_all()
Q["status"] = Q.txn_id.map(lambda t: STATUS.get(cases.get(t, {}).get("status"), "New"))
Q["investigated"] = Q.txn_id.map(lambda t: cases.get(t, {}).get("investigation") is not None)

# ---------------------------------------------------------------------------------- top bar
st.markdown("# 🛡️ UPI Fraud Investigator &nbsp;<small style='font-size:.9rem;color:#777'>Case workbench · synthetic data only · agents recommend, humans decide</small>", unsafe_allow_html=True)
m1, m2, m3, m4 = st.columns(4)
n = len(Q)
m1.metric("Total alerts", n)
m2.metric("% investigated", f"{100 * Q.investigated.mean():.0f}%", help="Alerts that went through the Investigator agent")
m3.metric("% escalated", f"{100 * (Q.score > 70).mean():.0f}%", help="Rule score above 70 (ESCALATE, high priority)")
fp = eval_stats()
m4.metric("False-positive rate (test cases)", f"{100 * fp[0] / fp[1]:.0f}%" if fp else "n/a",
          help=f"{fp[0]} of {fp[1]} genuinely legit test cases were flagged HOLD/BLOCK by the agents" if fp else "run tests/run_cases.py")
st.divider()

left, mid, right = st.columns([1.3, 1.7, 1.35], gap="medium")

# ---------------------------------------------------------------------------------- left: queue
with left:
    st.subheader("Alert queue")
    flt = st.selectbox("Show", ["All", "New", "Awaiting review", "Dismissed", "Approved", "Rejected", "More evidence"], label_visibility="collapsed")
    V = Q if flt == "All" else Q[Q.status == flt]
    show = V.assign(amount=V.amount_inr.map(lambda a: f"₹{a:,}"), case=V.case.fillna("").replace("", "—"),
                    txn=V.txn_id.str.replace("TXN_", "#"))[["case", "txn", "amount", "score", "status"]]
    show.columns = ["Case", "Txn", "Amount", "Risk", "Status"]
    ev = st.dataframe(show, hide_index=True, on_select="rerun", selection_mode="single-row", height=640,
                      column_config={"Risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d", width="small"),
                                     "Case": st.column_config.TextColumn(width="small"), "Txn": st.column_config.TextColumn(width="small"),
                                     "Amount": st.column_config.TextColumn(width="small"), "Status": st.column_config.TextColumn(width="medium")},
                      key="queue_table")
    rows = ev.selection.rows if ev and ev.selection else []
    if rows:
        st.session_state["sel"] = V.iloc[rows[0]].txn_id
    default = Q[Q.case == "TC02"].txn_id.iloc[0] if (Q.case == "TC02").any() else Q.txn_id.iloc[0]
    qp = st.query_params.get("case")                       # deep link, e.g. ?case=TC36
    if qp and (Q.case == qp).any():
        default = Q[Q.case == qp].txn_id.iloc[0]
        st.session_state.setdefault("sel", default)
    sel = st.session_state.get("sel", default)
    if sel not in set(Q.txn_id):
        sel = default

row = Q[Q.txn_id == sel].iloc[0]
case = cases.get(sel)

# ---------------------------------------------------------------------------------- middle: case
with mid:
    st.subheader(f"Case {row.case + ' · ' if row.case else ''}{sel}")
    if case is None:
        st.info("This alert has not been investigated yet.")
        st.write(f"**₹{row.amount_inr:,}** · {row.sender_id} → {row.receiver_id} · {row.timestamp} · rule score **{row.score}**")
        if st.button("▶ Run investigation", type="primary"):
            with st.spinner("Triage → Investigator → Explainer → Verifier …"):
                run_case(sel)
            st.rerun()
    else:
        t, tri = case["triage"]["txn"], case["triage"]
        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.markdown(f"**₹{t['amount_inr']:,}**  \n{t['sender_id']} → {t['receiver_id']}  \n🕒 {t['timestamp']}  \n📱 {t['device_id']}")
        with c2:
            cls = {"ESCALATE": "b-red", "INVESTIGATE": "b-amber", "DISMISS": "b-green"}[tri["decision"]]
            st.markdown(f"Triage {badge(tri['decision'], cls)}", unsafe_allow_html=True)
            st.progress(min(tri["risk_score"], 100) / 100, text=f"Rule risk score {tri['risk_score']}/100")
        fired = [r for r in tri["rules"] if r["fired"]]
        st.caption("Rules fired: " + (" · ".join(f"**{r['rule']}** +{r['points']}" for r in fired) if fired else "none"))
        st.caption(tri["summary"])

        inv = case["investigation"]
        tab1, tab2, tab3 = st.tabs(["Evidence timeline", "Beneficiary graph", "Agent trace"])
        with tab1:
            if inv is None:
                st.write("Dismissed at triage: no investigation was needed.")
            else:
                st.caption(f"Tools used by the Investigator: {', '.join(inv['tools_called'])}")
                for e in sorted(inv["evidence"], key=lambda e: {"fraud": 0, "legit": 1, "neutral": 2}[e["supports"]]):
                    v = e["value"] if isinstance(e["value"], str) else json.dumps(e["value"])
                    st.markdown(f'<div class="ev {e["supports"]}">{SIDE_ICON[e["supports"]]} <b>{e["id"]}</b> '
                                f'{e["finding"]}: <b>{v[:110]}</b><br><small>{e["tool"]} · {e["call_id"]} · fact [{e["fact_index"]}]'
                                f'{" — " + e["why"] if e["why"] else ""}</small></div>', unsafe_allow_html=True)
                if inv.get("open_questions"):
                    with st.expander("Open questions the data could not answer"):
                        for q in inv["open_questions"]:
                            st.write("• " + q)
        with tab2:
            fig = draw_graph(case)
            if fig is None:
                st.write("no data found: no payments by this sender in the 72h before the alert.")
            else:
                st.pyplot(fig, width="stretch")
                st.caption("🔵 flagged sender · 🔴 receiver · grey = merchants · light blue = other people · depth 2, last 72h")
        with tab3:
            for r in read_trace(run_id=case["run_id"]):
                if r["event"] in ("agent_start", "tool_call", "guardrail", "agent_output", "verification", "awaiting_human", "human_decision"):
                    icon = {"tool_call": "🔧", "guardrail": "🛡️", "agent_output": "✅", "verification": "🔎", "awaiting_human": "⏸️", "human_decision": "👤"}.get(r["event"], "▶")
                    tool = f" `{r['tool']}`" if r.get("tool") else ""
                    st.markdown(f"{icon} `{r['ts'][11:19]}` **{r['agent']}**{tool} — {r['summary'][:140]}")

# ---------------------------------------------------------------------------------- right: note + gate
with right:
    st.subheader("Case note")
    if case is None:
        st.write("—")
    else:
        ex, ver = case["explanation"], case["verification"]
        st.markdown(f"Recommendation {rec_badge(ex['recommendation'])} &nbsp; confidence **{ex['confidence']}** &nbsp; "
                    f"<small>({ex['word_count']} words · source: {ex['source']})</small>", unsafe_allow_html=True)
        note_html = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", ex["note_text"]).replace("\n- ", "<br>• ").replace("\n", "<br>")
        st.markdown(f'<div class="note">{note_html}</div>', unsafe_allow_html=True)
        ok = ver["passed"]
        with st.expander(f"{'✅' if ok else '❌'} Verifier: every claim checked against the trace log ({sum(c['ok'] for c in ver['checks'])}/{len(ver['checks'])})"):
            for c in ver["checks"]:
                st.write(("✅ " if c["ok"] else "❌ ") + c["name"] + (f" — {c['detail']}" if c["detail"] else ""))

        st.divider()
        status = case["status"]
        if status == "awaiting_human":
            st.markdown("**Your decision** &nbsp;<small>(the agents have executed nothing)</small>", unsafe_allow_html=True)
            reason = st.text_input("Reason (required to reject)", key=f"reason_{sel}")
            b1, b2, b3 = st.columns(3)
            if b1.button("✅ Approve", type="primary", use_container_width=True, key=f"ap_{sel}"):
                apply_human_decision(case, "Approve"); st.rerun()
            if b2.button("⛔ Reject", use_container_width=True, key=f"rj_{sel}"):
                if not reason.strip():
                    st.error("Please type a reason: it is saved to feedback.csv.")
                else:
                    apply_human_decision(case, "Reject", reason); st.rerun()
            if b3.button("🔍 More evidence", use_container_width=True, key=f"me_{sel}", disabled=case["investigation"] is None or case["deepened"] >= 2):
                with st.spinner("Investigator is gathering more evidence …"):
                    apply_human_decision(case, "More evidence", reason)
                    deepen_case(case)
                st.rerun()
        elif status == "dismissed":
            st.info("Dismissed at triage (rule score below 30). Nothing to approve.")
        else:
            st.success(f"Status: **{STATUS.get(status, status)}**" + (f" — {case['executed_action']}" if case.get("executed_action") else " — no action taken"))
            if case.get("human") and case["human"].get("reason"):
                st.caption("Reason logged: " + case["human"]["reason"])
            if st.button("↩ Reopen (demo)", key=f"ro_{sel}"):
                case.update(status="awaiting_human", executed_action=None, human=None); save_case(case); st.rerun()
