"""Figures for the FinCop paper (v12), drawn from the logged results in this repository.

    python -I paper/make_figures.py [REPO_ROOT]

Writes vector PDFs to paper/figures/. Run revision/analyses.py and
revision/experiments/router_baselines.py first. No API calls.

Palette: validated categorical slots 1-3 (blue, orange, aqua; all-pairs CVD-safe)
plus neutral grey for references. Every series also has a distinct marker or
hatch and a direct label, so figures read in greyscale print.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
OUT = ROOT / "revision" / "out"
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK, INK2, GRID = "#8a8a8a", "#191919", "#666666", "#e6e6e6"
COL_W = 3.45  # IEEE single column, inches

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "legend.fontsize": 6.8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "lines.linewidth": 1.4,
    "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
})


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


# --------------------------------------------------------------- Fig. 2 cost vs accuracy
def fig_cost_accuracy():
    """Zoomed on the useful range; SLM direct (far below) is reported in the caption, not plotted."""
    c = pd.read_csv(OUT / "a6_costs_two_schedules.csv")
    labels = {  # config -> (group, label, label offset in points (dx, dy), ha)
        ("FinQA", "2 SLM+PoT"): ("SLM only", "SLM+PoT", (6, 0), "left"),
        ("FinQA", "3 Frontier BM25"): ("Frontier only", "Frontier (BM25)", (-6, 0), "right"),
        ("FinQA", "4 Frontier hybrid (ref)"): ("Frontier only", "Frontier (hybrid), ref.", (-6, 0), "right"),
        ("FinQA", "5 Cascade"): ("Cascade / FinCop", "Cascade", (0, -9), "center"),
        ("FinQA", "6a Exec-Only"): ("Cascade / FinCop", "FinCop exec-only", (-6, 0), "right"),
        ("FinQA", "6b full 4D"): ("Cascade / FinCop", "FinCop 4D", (6, -1), "left"),
        ("FinQA", "6c 4D + gate"): ("Cascade / FinCop", "FinCop 4D + gate", (6, 4), "left"),
        ("ConvFinQA", "2 SLM+PoT"): ("SLM only", "SLM+PoT", (6, 0), "left"),
        ("ConvFinQA", "3 Frontier hybrid (ref)"): ("Frontier only", "Frontier (hybrid), ref.", (2, 9), "right"),
        ("ConvFinQA", "4a Exec-Only"): ("Cascade / FinCop", "FinCop exec-only", (0, 8), "center"),
        ("ConvFinQA", "4b full 4D"): ("Cascade / FinCop", "FinCop 4D", (0, -9), "center"),
    }
    ylims = {"FinQA": (71.4, 75.6), "ConvFinQA": (61.0, 67.8)}
    style = {"SLM only": (AQUA, "s"), "Frontier only": (ORANGE, "^"), "Cascade / FinCop": (BLUE, "o")}
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.15))
    for ax, ds in zip(axes, ("FinQA", "ConvFinQA")):
        d = c[c.dataset == ds]
        for r in d.itertuples():
            key = (ds, r.config)
            if key not in labels:
                continue  # SLM direct: off scale, given in the caption
            g, lab, (dx, dy), ha = labels[key]
            col, mk = style[g]
            ax.scatter(r.cost_1k_logged, r.acc_pct, s=30, color=col, marker=mk, edgecolor="white", linewidth=0.8, zorder=3)
            ax.annotate(lab, (r.cost_1k_logged, r.acc_pct), xytext=(dx, dy), textcoords="offset points",
                        fontsize=6.3, color=INK, ha=ha, va="center")
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
        ax.set_xlim(0.5, 30)
        ax.set_ylim(*ylims[ds])
        ax.set_xlabel("Cost per 1,000 queries (USD, logged prices, log scale)")
        ax.set_title(f"{ds} (n = {300 if ds == 'FinQA' else 150})", loc="left", color=INK)
        grid(ax, "both")
    axes[0].set_ylabel("Accuracy (%)")
    handles = [plt.Line2D([], [], color=style[k][0], marker=style[k][1], linestyle="", markersize=5, label=k) for k in style]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "fig_cost_accuracy.pdf")
    plt.close(fig)


# --------------------------------------------------------------- Fig. 3 mutation detection
def fig_mutation():
    mu = pd.read_csv(ROOT / "mutation_summary.csv")
    mu = mu[mu.n > 0].copy()
    pct = lambda s: float(s.split("(")[1].split("%")[0])
    mu["any"] = mu.any_static.map(pct)
    names = {"none (correct program)": "No fault (false alarms)", "scale_up_x1000": "Scale up ×1,000",
             "scale_down_div1000": "Scale down ÷1,000", "drop_division": "Division dropped",
             "swap_operands": "Operands swapped", "ungrounded_literal": "Ungrounded literal",
             "wrong_row_literal (control)": "Wrong-row literal"}
    mu["label"] = mu.operator.map(names)
    false_alarm = mu.loc[mu.operator == "none (correct program)", "any"].iloc[0]
    d = mu[mu.operator != "none (correct program)"].sort_values("any")
    fig, ax = plt.subplots(figsize=(COL_W, 1.95))
    y = np.arange(len(d))
    ax.barh(y, d["any"], height=0.62, color=BLUE, zorder=3)
    for yi, v, n in zip(y, d["any"], d.n):
        ax.text(v + 1.2, yi, f"{v:.1f}%  (n={n})", va="center", fontsize=6.4, color=INK)
    ax.axvline(false_alarm, color=GREY, linestyle=(0, (3, 2)), linewidth=1)
    ax.text(false_alarm + 1, len(d) - 0.45, f"false-alarm rate {false_alarm:.1f}%", fontsize=6.2, color=INK2)
    ax.set_yticks(y, d["label"])
    ax.set_xlim(0, 130)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Mutants flagged by any static check (%)")
    grid(ax, "x")
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(FIG / "fig_mutation.pdf")
    plt.close(fig)


# --------------------------------------------------------------- Fig. 4 routers
def fig_routers():
    rb = pd.read_csv(OUT / "router_baselines.csv")
    fq = pd.read_csv(ROOT / "fincop_v2_finqa_test300.csv")
    a_h, a_s = fq.acc_h_sbx.mean() * 100, fq.acc_s_hyb.mean() * 100
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    p = np.linspace(0, 30, 50)
    ax.plot(p, (1 - p / 100) * a_h + p / 100 * a_s, color=GREY, linestyle=(0, (3, 2)), linewidth=1, zorder=2)
    ax.text(29.5, (1 - 0.295) * a_h + 0.295 * a_s - 0.35, "random escalation", fontsize=6.2, color=INK2, ha="right", va="top")
    series = (("FinCop cascade", "FinCop (crash gate / full 4D)", BLUE, "o"),
              ("RouteLLM", "RouteLLM-BERT", ORANGE, "^"),
              ("Self-confidence", "Self-confidence", AQUA, "s"))
    for prefix, lab, col, mk in series:
        d = rb[rb.router.str.startswith(prefix)].sort_values("escalation_pct")
        ax.plot(d.escalation_pct, d.accuracy_pct, color=col, marker=mk, markersize=5, markeredgecolor="white",
                markeredgewidth=0.8, linewidth=1.2, zorder=3, label=lab)
    o = rb[rb.router.str.contains("only where Sonnet fixes it")].iloc[0]
    ax.scatter(o.escalation_pct, o.accuracy_pct, marker="*", s=70, color=INK, zorder=4)
    ax.annotate(f"oracle ({o.escalation_pct:.1f}% escalated)", (o.escalation_pct, o.accuracy_pct), xytext=(7, 0),
                textcoords="offset points", fontsize=6.3, color=INK, va="center", ha="left")
    ax.axhline(a_s, color=GREY, linewidth=0.8, zorder=1)
    ax.text(29.5, a_s + 0.12, f"always-frontier {a_s:.1f}%", fontsize=6.2, color=INK2, ha="right", va="bottom")
    ax.set_xlim(0, 30); ax.set_ylim(71.5, 77)
    ax.set_xlabel("Queries escalated to the frontier model (%)")
    ax.set_ylabel("FinQA accuracy (%)")
    grid(ax, "both")
    ax.legend(loc="center right", frameon=False, bbox_to_anchor=(1.0, 0.62))
    fig.tight_layout()
    fig.savefig(FIG / "fig_routers.pdf")
    plt.close(fig)


# --------------------------------------------------------------- Fig. 5 FinanceBench
def fig_financebench():
    t = pd.read_csv(OUT / "a12_financebench.csv")
    t = t[t.gate == "exec-only"].set_index("mode").loc[["gold_pages", "oracle_filing", "multi_filing"]]
    conds = ["Evidence pages\ngiven", "BM25 within\ngold filing", "BM25 across\nall filings"]
    systems = (("slm_acc", "SLM alone", AQUA, "////"), ("frontier_acc", "Frontier alone", ORANGE, "...."),
               ("fincop_acc", "FinCop", BLUE, ""))
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    x = np.arange(3); w = 0.26
    for i, (col_name, lab, col, hatch) in enumerate(systems):
        vals = t[col_name].values
        bars = ax.bar(x + (i - 1) * w, vals, width=w - 0.03, color=col, label=lab, hatch=hatch,
                      edgecolor="white", linewidth=0, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=6.2, color=INK)
    for xi, r in zip(x, t.itertuples()):
        ax.text(xi, -19, f"page R@5 {r.recall_page5:.0f}%\nesc. {r.escalation_pct:.0f}%", ha="center", fontsize=6,
                color=INK2, va="top")
    ax.set_xticks(x, conds)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    grid(ax, "y")
    ax.legend(loc="upper right", frameon=False, ncol=1)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.30)
    fig.savefig(FIG / "fig_financebench.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_cost_accuracy(); fig_mutation(); fig_routers(); fig_financebench()
    print("wrote", sorted(p.name for p in FIG.glob("*.pdf")))
