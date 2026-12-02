import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10
})

# ==========================================
# 1. FIGURE 1: SYSTEM ARCHITECTURE DIAGRAM
# ==========================================
fig, ax = plt.subplots(figsize=(9.5, 4.3), dpi=300)
ax.set_xlim(0, 10)
ax.set_ylim(0, 4.6)
ax.axis("off")

def draw_box(x, y, w, h, text, facecolor="#eef4fa", edgecolor="#1f4e78", lw=1.6, fontsize=9.5, bold=False):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.06,rounding_size=0.12",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        fontweight="bold" if bold else "normal", color="#111111"
    )

# Nodes
draw_box(0.2, 2.55, 1.75, 0.95, "Financial Query q\n(SEC 10-K / Table)", facecolor="#f2f4f8", edgecolor="#333333", bold=True)
draw_box(2.35, 2.55, 1.85, 0.95, "Sparse BM25 Index\nTop-k Retrieval &\nEntropy H_norm(q)", facecolor="#e8f1fa", edgecolor="#1f4e78")
draw_box(4.65, 2.55, 1.85, 0.95, "Dual-Gate Router\n1. H_norm(q) <= tau?\n2. Math Intent m(q)?", facecolor="#fff4e5", edgecolor="#c55a11", bold=True)

# 3 Execution Tiers
draw_box(7.05, 3.45, 2.75, 0.85, "Tier 1: SLM Direct\nHaiku 5.5 + BM25 ($0.47/1k)\n[H_norm <= tau, m(q)=0]", facecolor="#e8f5e9", edgecolor="#2e7d32")
draw_box(7.05, 2.15, 2.75, 0.95, "Tier 2: SLM + Python Sandbox\nHaiku 5.5 + Isolated exec()\n[H_norm <= tau, m(q)=1]", facecolor="#e3f2fd", edgecolor="#1565c0", bold=True)
draw_box(7.05, 0.55, 2.75, 1.15, "Tier 3: Frontier + Hybrid + Sandbox\nSonnet 5.5 + BM25/BGE + exec()\n[H_norm > tau or Tier-2 Fail]", facecolor="#f3e5f5", edgecolor="#6a1b9a", bold=True)

# Arrows
arrow_kw = dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", lw=1.6, color="#222222")
ax.annotate("", xy=(2.32, 3.02), xytext=(1.98, 3.02), arrowprops=arrow_kw)
ax.annotate("", xy=(4.62, 3.02), xytext=(4.23, 3.02), arrowprops=arrow_kw)

# Router to Tiers
ax.annotate("", xy=(7.02, 3.85), xytext=(6.53, 3.25), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.3", lw=1.5, color="#2e7d32"))
ax.text(6.62, 3.72, "Lookup", fontsize=8, color="#2e7d32", fontweight="bold")

ax.annotate("", xy=(7.02, 2.65), xytext=(6.53, 2.95), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.3", lw=1.5, color="#1565c0"))
ax.text(6.62, 2.92, "Math", fontsize=8, color="#1565c0", fontweight="bold")

ax.annotate("", xy=(7.02, 1.15), xytext=(5.58, 2.52), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.3", lw=1.5, color="#6a1b9a", connectionstyle="arc3,rad=0.22"))
ax.text(5.25, 1.45, "High Entropy\n(H_norm > tau)", fontsize=8, color="#6a1b9a", fontweight="bold")

# Fallback arrow Tier 2 -> Tier 3
ax.annotate("", xy=(8.42, 1.73), xytext=(8.42, 2.12), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.3", lw=1.5, ls="--", color="#c00000"))
ax.text(8.52, 1.88, "Exec Fail Fallback", fontsize=8, color="#c00000", fontweight="bold")

ax.set_title("FinCop: Cost-Aware Three-Tier Neuro-Symbolic RAG Architecture", fontsize=12, fontweight="bold", pad=6)
plt.tight_layout()
plt.savefig("fig1_architecture.pdf")
plt.savefig("fig1_architecture.png", dpi=300)
plt.close()

# ==========================================
# 2. FIGURE 2: PARETO COST-ACCURACY CURVE
# ==========================================
df = pd.read_csv("fincop_pareto_curve.csv")
fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=300)

ax.plot(
    df["Cost_Per_1k_USD"], df["Accuracy_Pct"],
    marker="o", markersize=8, linewidth=2.4, color="#1f4e78",
    label="FinCop (3-Tier Neuro-Symbolic Cascade)"
)

offsets = {0.15: (-18, -16), 0.45: (8, -12), 0.60: (8, -12), 0.80: (8, 6)}
for _, row in df[df["Entropy_Tau"].isin([0.15, 0.45, 0.60, 0.80])].iterrows():
    tau = row["Entropy_Tau"]
    dx, dy = offsets[tau]
    lbl = f"τ={tau:.2f}\n({row['Frontier_Esc_Pct']:.0f}% esc)"
    ax.annotate(
        lbl,
        (row["Cost_Per_1k_USD"], row["Accuracy_Pct"]),
        textcoords="offset points", xytext=(dx, dy),
        fontsize=9, color="#1f4e78", fontweight="bold"
    )

ax.scatter([8.97], [73.0], color="#c00000", s=95, zorder=5, marker="s", label="Always-Frontier (100% Sonnet+Sbx)")
ax.scatter([1.37], [74.0], color="#2e7d32", s=110, zorder=6, marker="*", label="Optimal Operating Point (τ=0.80: -84.7% Cost)")
ax.scatter([2.95], [32.5], color="#7f7f7f", s=80, marker="X", label="Ablation: w/o Python Sandbox (32.5%)")

ax.set_xlabel("Inference Cost per 1,000 Queries (USD)")
ax.set_ylabel("Scale-Invariant Exact Match Accuracy (%)")
ax.set_title("Cost–Accuracy Pareto Frontier on FinQA (n=200)")
ax.set_xlim(0.5, 10.2)
ax.set_ylim(25, 82)
ax.grid(True, linestyle="--", alpha=0.45)
ax.legend(loc="lower right", frameon=True, fontsize=8.5)

plt.tight_layout()
plt.savefig("fig2_pareto.pdf")
plt.savefig("fig2_pareto.png", dpi=300)
plt.close()

print("SUCCESS: Created 'fig1_architecture.pdf/.png' and 'fig2_pareto.pdf/.png'!")
