"""Write revision/paper/numbers.tex: every figure quoted in the revised text, as LaTeX macros.

    python -I revision/make_paper_numbers.py [REPO_ROOT] [--schedule logged|paper_4_5_rates]

Run revision/analyses.py and revision/experiments/router_baselines.py first.
`--schedule` chooses which price schedule the cost macros use (see COST NOTE in
analyses.py). Accuracy and statistics do not depend on it.
"""
import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("root", nargs="?", default=".")
ap.add_argument("--schedule", default="logged", choices=["logged", "paper_4_5_rates"])
a = ap.parse_args()
ROOT = Path(a.root)
OUT = ROOT / "revision" / "out"
PAPER = ROOT / "revision" / "paper"
PAPER.mkdir(parents=True, exist_ok=True)

ni = pd.read_csv(OUT / "a1_noninferiority.csv")
tr = pd.read_csv(OUT / "a2_per_trap.csv")
ab = pd.read_csv(OUT / "a4_static_check_ablation.csv")
mat = pd.read_csv(OUT / "a5_materiality_coverage.csv")
co = pd.read_csv(OUT / "a6_costs_two_schedules.csv")
rb = pd.read_csv(OUT / "router_baselines.csv")
mu = pd.read_csv(ROOT / "mutation_summary.csv")

macros = {}


def m(name, val):
    macros[name] = val


def nrow(ds, cfg, ref):
    return ni[(ni.dataset == ds) & (ni.config.str.startswith(cfg)) & (ni.reference.str.contains(ref))].iloc[0]


def p(x):
    return f"{x:.4f}" if x < 0.001 else f"{x:.3f}"


for cfg, tag in (("6a", "ExecOnly"), ("6b", "FullFour"), ("6c", "Gate"), ("2 ", "BaseTwo"), ("5 ", "Cascade")):
    for ref, rtag in (("BM25", "Bm"), ("hybrid", "Hy")):
        r = nrow("FinQA", cfg, ref)
        m(f"fq{tag}Diff{rtag}", f"{r['diff']:+.2f}")
        m(f"fq{tag}CI{rtag}", f"[{r.lo90:+.2f}, {r.hi90:+.2f}]")
        for mg, word in ((2, "Two"), (3, "Three"), (5, "Five")):
            m(f"fq{tag}Tost{word}{rtag}", p(r[f"tost_{mg}pp"]))
    m(f"fq{tag}Acc", f"{nrow('FinQA', cfg, 'hybrid').acc:.1f}")
    m(f"fq{tag}N", f"{nrow('FinQA', cfg, 'hybrid').n_correct}")
for cfg, tag in (("4a", "ExecOnly"), ("4b", "FullFour"), ("2 ", "BaseTwo")):
    r = nrow("ConvFinQA", cfg, "hybrid")
    m(f"cv{tag}Acc", f"{r.acc:.1f}"); m(f"cv{tag}Diff", f"{r['diff']:+.2f}")
    m(f"cv{tag}CI", f"[{r.lo90:+.2f}, {r.hi90:+.2f}]"); m(f"cv{tag}TostFive", p(r.tost_5pp))

sch = a.schedule
for ds, pre in (("FinQA", "fq"), ("ConvFinQA", "cv")):
    for cfg, tag in (("1 ", "Direct"), ("2 ", "BaseTwo"), ("3 Frontier BM25", "FrtBm"), ("Frontier hybrid", "FrtHy"),
                     ("3 Frontier hybrid", "FrtHy"), ("5 ", "Cascade"), ("6a", "ExecOnly"), ("6b", "FullFour"),
                     ("6c", "Gate"), ("4a", "ExecOnly"), ("4b", "FullFour")):
        sel = co[(co.dataset == ds) & (co.config.str.contains(cfg, regex=False))]
        if sel.empty:
            continue
        r = sel.iloc[0]
        m(f"{pre}{tag}Cost", f"{r[f'cost_1k_{sch}']:.2f}")
        m(f"{pre}{tag}Save", f"{r[f'saving_pct_{sch}']:.1f}")
        m(f"{pre}{tag}Esc", f"{r.esc_pct:.1f}")
        m(f"{pre}{tag}Lat", f"{r.lat_mean:.2f}")

ov = tr[tr.trap == "Overall"].iloc[0]
m("advStaticFlags", int(ov.static_flags)); m("advStaticTP", int(ov.static_tp)); m("advRuntimeFlags", int(ov.runtime_flags))
full = ab[ab.variant.str.startswith("Full 4D")].iloc[0]
m("fqStaticFlags", int(full.static_flags)); m("fqStaticTP", int(full.static_tp))
m("fqStaticPrec", f"{full.static_precision:.1f}"); m("fqStaticRecall", f"{full.static_recall_runnable_errors:.1f}")


def mut(op, col="any_static"):
    s = mu[mu.operator == op][col].iloc[0]
    return s.split("(")[1].split("%")[0]


m("mutFalseAlarm", mut("none (correct program)")); m("mutScaleUp", mut("scale_up_x1000"))
m("mutDropDiv", mut("drop_division")); m("mutUngrounded", mut("ungrounded_literal"))
m("mutSwap", mut("swap_operands")); m("mutScaleDown", mut("scale_down_div1000")); m("mutWrongRow", mut("wrong_row_literal (control)"))
m("mutN", int(mu[mu.operator == "none (correct program)"].n.iloc[0]))

fqm = mat[mat.dataset == "FinQA test"].iloc[0]
m("gateHits", int(fqm.current_hits)); m("gateHitsExpanded", int(fqm.expanded_hits))

rnd = rb[rb.router.str.startswith("Random at 3.0")].iloc[0]
orc = rb[rb.router.str.contains("only where Sonnet fixes")].iloc[0]
fc3 = rb[rb.router.str.startswith("FinCop cascade exec-only")].iloc[0]
m("routerFinCopThree", f"{fc3.accuracy_pct:.1f}"); m("routerRandomThree", f"{rnd.accuracy_pct:.1f}"); m("routerOracleAcc", f"{orc.accuracy_pct:.1f}")
m("routerOracleEsc", f"{orc.escalation_pct:.1f}")

dt = pd.read_csv(OUT / "a9_dev_tuning.csv")
sel = dt[dt.selected].iloc[0]
m("devTau", f"{sel.tau:.1f}"); m("devAcc", f"{sel.dev_acc_pct:.1f}"); m("devCost", f"{sel.dev_cost_per_1k:.2f}")

ve_csv, ve_rep = OUT / "a4b_v_evid_ablation.csv", OUT / "a4b_v_evid_reproduction.txt"
if ve_csv.exists() and ve_rep.exists():
    ve = pd.read_csv(ve_csv)
    rep, tot = ve_rep.read_text().split()
    m("evidSettings", len(ve)); m("evidRep", rep); m("evidRepOf", tot)
    lo, hi = ve.accuracy_pct.min(), ve.accuracy_pct.max()
    m("evidAcc", f"{lo:.1f}" if round(lo, 1) == round(hi, 1) else f"{lo:.1f}--{hi:.1f}")
    m("evidPrecMin", f"{ve.static_precision.min():.1f}"); m("evidPrecMax", f"{ve.static_precision.max():.1f}")
    m("evidEscMin", f"{ve.escalation_pct.min():.1f}"); m("evidEscMax", f"{ve.escalation_pct.max():.1f}")
else:
    print("NOTE: run revision/experiments/v_evid_ablation.py to fill the V_evid macros")
    for k in ("evidSettings", "evidRep", "evidRepOf", "evidAcc", "evidPrecMin", "evidPrecMax", "evidEscMin", "evidEscMax"):
        m(k, r"\textbf{??}")

rl = OUT / "a10_routellm_vs_fincop.csv"
if rl.exists():
    t = pd.read_csv(rl).set_index("operating_point")
    for op, tag in (("exec-only", "Low"), ("full 4D", "High")):
        r = t.loc[op]
        m(f"rl{tag}Esc", f"{r.routellm_escalated / 3:.1f}"); m(f"rl{tag}K", int(r.routellm_escalated))
        m(f"rl{tag}Acc", f"{r.routellm_correct / 3:.1f}"); m(f"rl{tag}Err", int(r.routellm_escalated_errors))
        m(f"rl{tag}FinK", int(r.fincop_escalated)); m(f"rl{tag}FinErr", int(r.fincop_escalated_errors))
        m(f"rl{tag}P", f"{r.mcnemar_p:.2f}")
    m("rlAuroc", f"{t.auroc_routellm_vs_haiku_error.iloc[0]:.3f}")
else:
    print("NOTE: run router_baselines.py --routellm, then analyses.py, to fill the RouteLLM macros")
    for tag in ("Low", "High"):
        for k in ("Esc", "K", "Acc", "Err", "FinK", "FinErr", "P"):
            m(f"rl{tag}{k}", r"\textbf{??}")
    m("rlAuroc", r"\textbf{??}")

sc_t, sc_c = OUT / "a11_selfconf_vs_fincop.csv", OUT / "a11_selfconf_calibration.csv"
if sc_t.exists() and sc_c.exists():
    t = pd.read_csv(sc_t).set_index("operating_point"); c = pd.read_csv(sc_c).iloc[0]
    for op, tag in (("exec-only", "Low"), ("full 4D", "High")):
        r = t.loc[op]
        m(f"sc{tag}K", int(r.selfconf_escalated)); m(f"sc{tag}Esc", f"{r.selfconf_escalated / 3:.1f}")
        m(f"sc{tag}Acc", f"{r.selfconf_correct / 3:.1f}"); m(f"sc{tag}Crash", int(r.selfconf_escalated_crashed))
        m(f"sc{tag}Run", int(r.selfconf_escalated_runnable)); m(f"sc{tag}RunErr", int(r.selfconf_escalated_runnable_errors))
        m(f"sc{tag}P", f"{r.mcnemar_p:.2f}")
    m("scAuroc", f"{c.auroc_low_conf_vs_error:.3f}"); m("scMeanConf", f"{c.mean_confidence * 100:.0f}")
    m("scAccRun", f"{c.actual_accuracy * 100:.0f}"); m("scEce", f"{c.ece_5bin:.2f}")
    m("scUnread", int(c.unreadable_replies_all_splits)); m("scRunErrRate", f"{(1 - c.actual_accuracy) * 100:.1f}")
else:
    print("NOTE: run router_baselines.py --selfconf, then analyses.py, to fill the self-confidence macros")
    for k in ("LowK", "LowEsc", "LowAcc", "LowCrash", "LowRun", "LowRunErr", "LowP", "HighK", "HighEsc", "HighAcc",
              "HighCrash", "HighRun", "HighRunErr", "HighP", "Auroc", "MeanConf", "AccRun", "Ece", "Unread", "RunErrRate"):
        m(f"sc{k}", r"\textbf{??}")

fb_path = OUT / "a12_financebench.csv"
FB_KEYS = ("SlmAcc", "FrtAcc", "FinAcc", "Esc", "FinCost", "FrtCost", "Save", "PageR", "DocR", "Abst", "AbstHit",
           "AbstMiss", "Misses", "AbstEsc", "FrtAbst", "FinAccFour", "EscFour", "FinCostFour", "SaveFour")
if fb_path.exists():
    fb = pd.read_csv(fb_path)
    m("fbN", int(fb.n.iloc[0])); m("fbTrunc", int(fb[fb.gate == "exec-only"].frontier_truncated.sum()))
    for mode, tag in (("gold_pages", "Gold"), ("oracle_filing", "Oracle"), ("multi_filing", "Multi")):
        x = fb[(fb["mode"] == mode) & (fb.gate == "exec-only")].iloc[0]
        y = fb[(fb["mode"] == mode) & (fb.gate == "full 4D")].iloc[0]
        vals = dict(SlmAcc=f"{x.slm_acc:.1f}", FrtAcc=f"{x.frontier_acc:.1f}", FinAcc=f"{x.fincop_acc:.1f}",
                    Esc=f"{x.escalation_pct:.1f}", FinCost=f"{x.fincop_cost_1k:.2f}", FrtCost=f"{x.frontier_cost_1k:.2f}",
                    Save=f"{x.saving_vs_frontier_pct:.0f}", PageR=f"{x.recall_page5:.1f}", DocR=f"{x.recall_doc5:.1f}",
                    Abst=int(x.slm_abstentions), AbstHit=int(x.slm_abstain_when_hit), AbstMiss=int(x.slm_abstain_when_miss),
                    Misses=int(x.page_misses), AbstEsc=int(x.abstentions_escalated), FrtAbst=int(x.frontier_abstentions),
                    FinAccFour=f"{y.fincop_acc:.1f}", EscFour=f"{y.escalation_pct:.1f}", FinCostFour=f"{y.fincop_cost_1k:.2f}",
                    SaveFour=f"{y.saving_vs_frontier_pct:.0f}")
        for k in FB_KEYS:
            m(f"fb{tag}{k}", vals[k])
        m(f"fb{tag}P", f"{x.mcnemar_p:.2f}"); m(f"fb{tag}Wins", int(x.fincop_wins)); m(f"fb{tag}Losses", int(x.frontier_wins))
    m("fbMinP", f"{fb[fb.gate == 'exec-only'].mcnemar_p.min():.2f}")
    mm = fb[(fb["mode"] == "multi_filing") & (fb.gate == "exec-only")].iloc[0]
    m("fbMultiFrtNoDoc", int(mm.frontier_correct_without_gold_doc)); m("fbMultiDocMisses", int(mm.gold_doc_misses))
else:
    print("NOTE: run financebench_multifiling.py, then analyses.py, to fill the FinanceBench macros")
    m("fbMinP", r"\textbf{??}"); m("fbN", r"\textbf{??}"); m("fbTrunc", r"\textbf{??}"); m("fbMultiFrtNoDoc", r"\textbf{??}"); m("fbMultiDocMisses", r"\textbf{??}")
    for tag in ("Gold", "Oracle", "Multi"):
        for k in FB_KEYS + ("P", "Wins", "Losses"):
            m(f"fb{tag}{k}", r"\textbf{??}")

lines = [f"% Generated by revision/make_paper_numbers.py (cost schedule: {sch}). Do not edit by hand."]
for k, v in macros.items():
    lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
(PAPER / "numbers.tex").write_text("\n".join(lines) + "\n", newline="\n")
print(f"wrote {len(macros)} macros to {PAPER / 'numbers.tex'} (schedule={sch})")
