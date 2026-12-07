"""Draws two example graphs from the real synthetic data (for explanation / README)."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools import TOOLS
from tools.common import query

# ---------- 1. mule ring: 4 mules -> 12 shared beneficiaries ----------
df = query("SELECT * FROM transactions WHERE sender_id BETWEEN 'USER_401' AND 'USER_404' "
           "AND receiver_id BETWEEN 'USER_601' AND 'USER_612'")
G = nx.DiGraph()
for (a, b), g in df.groupby(["sender_id", "receiver_id"]):
    G.add_edge(a, b, w=g.amount_inr.sum())
mules = sorted({a for a, _ in G.edges}); bens = sorted({b for _, b in G.edges})
pos = {m: (0, -i * 3) for i, m in enumerate(mules)}
pos.update({b: (4, -i * 1.0 + 0.5) for i, b in enumerate(bens)})
shared = {b for b in bens if G.in_degree(b) > 1}
fig, ax = plt.subplots(figsize=(10, 7))
nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#999", alpha=.6, arrows=True, arrowsize=10,
                       connectionstyle="arc3,rad=0.03", node_size=900)
nx.draw_networkx_nodes(G, pos, nodelist=mules, node_color="#d62728", node_size=1500, ax=ax)
nx.draw_networkx_nodes(G, pos, nodelist=sorted(shared), node_color="#ff9d3b", node_size=1100, ax=ax,
                       edgecolors="black", linewidths=2.5)
nx.draw_networkx_nodes(G, pos, nodelist=sorted(set(bens) - shared), node_color="#ffd9a8", node_size=1100, ax=ax)
nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
for b in shared:
    x, y = pos[b]; ax.text(x + .35, y, f"paid by {G.in_degree(b)} mules", fontsize=8, va="center", color="#7a3b00")
ax.set_title("Mule ring from the synthetic data: 4 mule accounts (red) -> 12 beneficiaries\n"
             "bold-outlined = paid by MORE THAN ONE mule (invisible to per-account counts)", fontsize=11)
ax.axis("off"); fig.tight_layout(); fig.savefig(ROOT / "docs/example_mule_ring.png", dpi=130); plt.close(fig)

# ---------- 2. what get_beneficiary_graph returns for TC03 (fan-in) ----------
tc = {c["case_id"]: c for c in json.loads((ROOT / "data/test_cases.json").read_text())}
r = query("SELECT * FROM transactions WHERE txn_id=?", (tc["TC03"]["txn_id"],)).iloc[0]
out = TOOLS["get_beneficiary_graph"](r.sender_id, r.timestamp)
H = nx.node_link_graph(out["data"]["graph_json"], edges="edges")
col = {"merchant": "#b0b7c3", "person": "#9ecae1", "payroll": "#c7e9c0"}
colors = ["#1f77b4" if n == r.sender_id else "#d62728" if n == r.receiver_id else col[H.nodes[n]["kind"]] for n in H]
size = [1500 if n in (r.sender_id, r.receiver_id) else 600 for n in H]
fig, ax = plt.subplots(figsize=(10, 7))
p = nx.spring_layout(H, seed=3, k=1.1)
nx.draw_networkx_edges(H, p, ax=ax, edge_color="#888", alpha=.7, arrowsize=12, node_size=size,
                       width=[1 + H[u][v]["n_txns"] * .5 for u, v in H.edges])
nx.draw_networkx_nodes(H, p, node_color=colors, node_size=size, ax=ax, edgecolors="#333")
nx.draw_networkx_labels(H, p, font_size=7, ax=ax)
ax.set_title(f"TC03: graph returned by get_beneficiary_graph for flagged sender {r.sender_id} (blue)\n"
             f"red = {r.receiver_id}, receiving from many senders; grey = merchants; light blue = other people", fontsize=11)
ax.axis("off"); fig.tight_layout(); fig.savefig(ROOT / "docs/example_tc03_graph.png", dpi=130); plt.close(fig)
print("saved", out["summary"])
