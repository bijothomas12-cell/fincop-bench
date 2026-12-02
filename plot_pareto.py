import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("fincop_pareto_curve.csv")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 10
})

fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=300)

# Plot FinCop Pareto Curve
ax.plot(
    df["Cost_Per_1k_USD"], df["Accuracy_Pct"],
    marker="o", markersize=8, linewidth=2.4, color="#1f4e78",
    label="FinCop (3-Tier Neuro-Symbolic Cascade)"
)

# Annotate entropy thresholds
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

# Highlight Always-Frontier vs Operating Point
ax.scatter([8.97], [73.0], color="#c00000", s=95, zorder=5, marker="s", label="Always-Frontier (100% Sonnet+Sbx)")
ax.scatter([1.37], [74.0], color="#2e7d32", s=110, zorder=6, marker="*", label="Optimal Operating Point (τ=0.80: -84.7% Cost)")

# Plot w/o Sandbox Ablation point
ax.scatter([2.95], [32.5], color="#7f7f7f", s=80, marker="X", label="Ablation: w/o Python Sandbox (32.5%)")

ax.set_xlabel("Inference Cost per 1,000 Queries (USD)")
ax.set_ylabel("Scale-Invariant Exact Match Accuracy (%)")
ax.set_title("Cost–Accuracy Pareto Frontier on FinQA (n=200)")
ax.set_xlim(0.5, 10.2)
ax.set_ylim(25, 82)
ax.grid(True, linestyle="--", alpha=0.45)
ax.legend(loc="lower right", frameon=True)

plt.tight_layout()
plt.savefig("fig2_pareto.pdf")
plt.savefig("fig2_pareto.png", dpi=300)
print("Saved 'fig2_pareto.pdf' and 'fig2_pareto.png'!")
