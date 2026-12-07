"""Fan-in example: the last payment of a 10-sender burst into one account, drawn from the tool's own graph output."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools import TOOLS
from tools.common import query

# the receiver with the biggest 1-hour crowd among USER_411..414; flag its latest payment
best = None
for rec in ("USER_411", "USER_412", "USER_413", "USER_414"):
    d = query("SELECT * FROM transactions WHERE receiver_id=? ORDER BY timestamp", (rec,))
    if best is None or d.sender_id.nunique() > best[1].sender_id.nunique():
        best = (rec, d)
rec, d = best
r = d.iloc[-1]                                   # flagged txn = last sender to arrive
out = TOOLS["get_beneficiary_graph"](r.sender_id, r.timestamp)
H = nx.node_link_graph(out["data"]["graph_json"], edges="edges")
inbound = [u for u, v in H.in_edges(rec)]
S = H.subgraph(set(inbound) | {rec, r.sender_id}).copy()

t0 = d.ts.min()
lab = {}
for u, v, a in S.edges(data=True):
    mins = (query("SELECT timestamp FROM transactions WHERE sender_id=? AND receiver_id=? ORDER BY timestamp", (u, v)).iloc[0, 0])
    lab[(u, v)] = f"Rs {a['total']:,}"
pos = {rec: (0, 0)}
others = [n for n in S if n != rec]
import math
for i, n in enumerate(others):
    ang = 2 * math.pi * i / len(others)
    pos[n] = (3 * math.cos(ang), 3 * math.sin(ang))
fig, ax = plt.subplots(figsize=(10, 8))
nx.draw_networkx_edges(S, pos, ax=ax, edge_color="#777", width=2, arrowsize=18, node_size=1500)
nx.draw_networkx_nodes(S, pos, nodelist=[n for n in others if n != r.sender_id], node_color="#9ecae1", node_size=1500, ax=ax, edgecolors="#333")
nx.draw_networkx_nodes(S, pos, nodelist=[r.sender_id], node_color="#1f77b4", node_size=1900, ax=ax, edgecolors="black", linewidths=2.5)
nx.draw_networkx_nodes(S, pos, nodelist=[rec], node_color="#d62728", node_size=2600, ax=ax, edgecolors="black")
nx.draw_networkx_labels(S, pos, font_size=8, ax=ax)
nx.draw_networkx_edge_labels(S, pos, edge_labels=lab, font_size=8, ax=ax, label_pos=0.35,
                             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=.85))
f = {x["finding"]: x["value"] for x in out["facts"]}
key = [k for k in f if k.startswith(f"inbound crowd at {rec}")][0]
n60, n72, share, total = f[key]
span = (d.ts.max() - d.ts.min()).total_seconds() / 60
ax.set_title(f"FAN-IN: {len(inbound)} different senders -> {rec} within {span:.0f} minutes\n"
             f"flagged payment = blue node ({r.sender_id}, the last to arrive); red = receiver", fontsize=12)
ax.text(0.5, -0.02, f"get_beneficiary_graph facts: distinct senders 60min={n60}, 72h={n72}, share first-time={share}, total INR={total:,}",
        transform=ax.transAxes, ha="center", fontsize=10, bbox=dict(fc="#fff7e0", ec="#cc9900"))
ax.axis("off"); ax.margins(.12); fig.tight_layout(); fig.savefig(ROOT / "docs/example_fan_in.png", dpi=130)
print(rec, r.txn_id, r.sender_id, "senders:", len(inbound), "|", n60, n72, share, total)
