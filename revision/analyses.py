"""Reviewer-revision analyses for the FinCop paper, run only on logged outputs.

Usage:  python -I revision/analyses.py [REPO_ROOT] [--out revision/out]

No API calls and no network: every number comes from the CSVs already in the
repository. Outputs (CSV + LaTeX) go to revision/out/.

Analyses
  A1  Non-inferiority (TOST) against BOTH frontier references, margins 2/3/5 pp
  A2  Per-trap flag precision on the adversarial suite
  A3  Per-tier query and cost breakdown; why Row 5 and Row 6b match
  A4  Static-check ablation (V_unit percentage cap, V_unit scale rule, V_sem,
      leave-one-check-out), recomputed from the logged programs
  A5  Materiality-gate coverage: current keyword list vs an expanded list
  A6  Cost under two price schedules (as logged vs rescaled), see COST NOTE
  A7  Paper-vs-repository consistency check
"""
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else Path(".")
OUT = ROOT / "revision" / "out"
OUT.mkdir(parents=True, exist_ok=True)

# LaTeX fragments kept outside f-string expressions (backslashes there need Python 3.12+)
TO_TEX, PCT_TEX, US_TEX, ROW_END = r"$\to$", r"\%", r"\_", "\\\\"

BOOL_PREFIXES = ("did ", "was ", "were ", "is ", "are ", "does ", "do ", "has ", "have ")
MARGINS = (0.02, 0.03, 0.05)

# COST NOTE: run-time costs were logged at the rates hard-coded in the run
# scripts (Haiku $0.10/$0.50, Sonnet $2/$10 per 1M tokens). Because input and
# output rates scale by the same factor within each model, logged cost can be
# rescaled exactly to another schedule. Edit RESCALE to match the paper.
RESCALE = {"logged": (1.0, 1.0), "paper_4_5_rates": (10.0, 1.5)}  # (haiku, sonnet)


def is_boolean(q):
    return str(q).strip().lower().startswith(BOOL_PREFIXES)


# ---------------------------------------------------------------- statistics
def paired(a, ref, margin):
    diff = np.asarray(a, float) - np.asarray(ref, float)
    m, se, dof = diff.mean(), stats.sem(diff), len(diff) - 1
    b = int(((a == 1) & (ref == 0)).sum())
    c = int(((a == 0) & (ref == 1)).sum())
    mc = stats.binomtest(min(b, c), b + c).pvalue if b + c else 1.0
    if se == 0:
        return dict(diff=m, lo90=m, hi90=m, tost=float("nan"), mcnemar=mc, wins=b, losses=c)
    tost = max(1 - stats.t.cdf((m + margin) / se, dof), stats.t.cdf((m - margin) / se, dof))
    lo, hi = stats.t.interval(0.90, dof, loc=m, scale=se)
    return dict(diff=m, lo90=lo, hi90=hi, tost=tost, mcnemar=mc, wins=b, losses=c)


# ------------------------------------------------------------------ policies
def policy(df, gate, tier1=True, materiality=False):
    """Identical routing to reproduce_paper_tables.py (tau* = 1.0).

    Returns per-query arrays plus the tier label and the Haiku / Sonnet split
    of cost (needed to rescale prices)."""
    rows = []
    for r in df.itertuples():
        i_flag = getattr(r, "i_flag", 0)
        if materiality and i_flag == 1:
            rows.append((r.acc_s_hyb, 0.0, r.cost_s_hyb, r.lat_s_hyb, 1, "T3_materiality"))
        elif tier1 and "question" in df.columns and is_boolean(r.question) and i_flag == 0:
            rows.append((r.acc_h_dir, r.cost_h_dir, 0.0, r.lat_h_dir, 0, "T1_direct"))
        elif getattr(r, gate) == 1:
            rows.append((r.acc_h_sbx, r.cost_h_sbx, 0.0, r.lat_h_sbx, 0, "T2_accepted"))
        else:
            rows.append((r.acc_s_hyb, r.cost_h_sbx, r.cost_s_hyb, r.lat_h_sbx + r.lat_s_hyb, 1, "T3_escalated"))
    a, ch, cs, lat, e, t = zip(*rows)
    return dict(acc=np.array(a, float), cost_h=np.array(ch), cost_s=np.array(cs),
                lat=np.array(lat), esc=np.array(e), tier=list(t))


def single(acc, cost, lat, model):
    acc = np.asarray(acc, float)
    z = np.zeros(len(acc))
    return dict(acc=acc, cost_h=np.asarray(cost) if model == "h" else z,
                cost_s=np.asarray(cost) if model == "s" else z, lat=np.asarray(lat),
                esc=z if model == "h" else np.ones(len(acc)), tier=None)


def cost_per_1k(p, schedule):
    kh, ks = RESCALE[schedule]
    return float((p["cost_h"] * kh + p["cost_s"] * ks).mean() * 1000)


# --------------------------------------------------- static-check recompute
SCALE_CONSTS = (1000, 1000000, 1e3, 1e6)


def ast_features(code):
    tree = ast.parse(code)
    has_div = has_sub = has_scale = False
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Div):
                has_div = True
            elif isinstance(node.op, ast.Sub):
                has_sub = True
            elif isinstance(node.op, ast.Mult):
                for side in (node.left, node.right):
                    if isinstance(side, ast.Constant) and side.value in SCALE_CONSTS:
                        has_scale = True
    return has_div, has_sub, has_scale


def v_unit(question, result, code, pct_cap=5.0, scale_rule=True):
    q = str(question).lower()
    asks_pct = bool(re.search(r"(percent|percentage|%)", q))
    if pct_cap is not None and asks_pct and abs(result) > pct_cap:
        return False
    if scale_rule:
        try:
            _, _, has_scale = ast_features(code)
        except SyntaxError:
            return True
        if has_scale and not re.search(r"(thousand|million|billion)", q):
            return False
    return True


def v_sem(question, code):
    q = str(question).lower()
    try:
        has_div, has_sub, _ = ast_features(code)
    except SyntaxError:
        return True
    needs_div = bool(re.search(r"\b(percent|percentage|ratio|average|mean|proportion|margin|return|rate)\b|%", q))
    needs_sub = bool(re.search(r"\b(change|difference|increase|decrease|growth)\b", q))
    if needs_div and not has_div:
        return False
    if needs_sub and not (has_sub or has_div):
        return False
    return True


# ------------------------------------------------------------------- loaders
def load():
    rd = lambda f: pd.read_csv(ROOT / f, float_precision="round_trip")
    fq, dev, cv, adv = (rd("fincop_v2_finqa_test300.csv"), rd("fincop_v2_dev.csv"),
                        rd("fincop_v2_convfinqa_fixed150.csv"), rd("fincop_adversarial_stress50.csv"))
    fq["flags"] = fq.flags_h.apply(json.loads)
    return fq, dev, cv, adv


def fmt_p(p):
    return "n/a" if p != p else (r"\ensuremath{<}0.0001" if p < 1e-4 else f"{p:.4f}")


# ======================================================================= A1
def a1_noninferiority(fq, cv):
    cfg_fq = {
        "2 SLM+PoT (no fallback)": single(fq.acc_h_sbx, fq.cost_h_sbx, fq.lat_h_sbx, "h"),
        "5 Two-tier cascade": policy(fq, "pass_4d_h", tier1=False),
        "6a FinCop Exec-Only": policy(fq, "exec_only_h"),
        "6b FinCop full 4D": policy(fq, "pass_4d_h"),
        "6c FinCop 4D + regulatory-topic gate": policy(fq, "pass_4d_h", materiality=True),
    }
    refs_fq = {"Frontier+PoT (BM25)": fq.acc_s_bm25.values, "Frontier+PoT (hybrid)": fq.acc_s_hyb.values}
    cfg_cv = {
        "2 SLM+PoT (no fallback)": single(cv.acc_h_sbx, cv.cost_h_sbx, cv.lat_h_sbx, "h"),
        "4a FinCop Exec-Only": policy(cv, "exec_only_h", tier1=False),
        "4b FinCop full 4D": policy(cv, "pass_4d_h", tier1=False),
    }
    refs_cv = {"Frontier+PoT (hybrid)": cv.acc_s_hyb.values}
    rows = []
    for ds, cfgs, refs in (("FinQA", cfg_fq, refs_fq), ("ConvFinQA", cfg_cv, refs_cv)):
        for ref_name, ref in refs.items():
            for name, p in cfgs.items():
                r = {"dataset": ds, "reference": ref_name, "config": name,
                     "acc": p["acc"].mean() * 100, "n_correct": int(p["acc"].sum())}
                for mg in MARGINS:
                    s = paired(p["acc"], ref, mg)
                    r[f"tost_{int(mg*100)}pp"] = s["tost"]
                r.update({k: v for k, v in paired(p["acc"], ref, 0.05).items() if k != "tost"})
                r["diff"] *= 100; r["lo90"] *= 100; r["hi90"] *= 100
                rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "a1_noninferiority.csv", index=False, lineterminator="\n")

    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Dataset & Configuration vs.\ reference & Acc. & $\Delta$ (pp) & 90\% CI (pp) & TOST $\pm$2 & TOST $\pm$3 & TOST $\pm$5 \\",
             r"\midrule"]
    for r in t.itertuples():
        ref_short = "BM25" if "BM25" in r.reference else "hybrid"
        lines.append(f"{r.dataset} & {r.config} vs.\\ {ref_short} & {r.acc:.1f} & {r.diff:+.2f} & "
                     f"[{r.lo90:+.2f}, {r.hi90:+.2f}] & {fmt_p(r.tost_2pp)} & {fmt_p(r.tost_3pp)} & {fmt_p(r.tost_5pp)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "a1_noninferiority.tex").write_text("\n".join(lines) + "\n", newline="\n")
    return t


# ======================================================================= A2
TRAPS = {0: "T0 thousands -> millions", 1: "T1 operating vs total revenue",
         2: "T2 parenthetical net loss", 3: "T3 billions vs millions", 4: "T4 restated prior year"}


def a2_traps(adv):
    adv = adv.copy()
    adv["runtime"] = adv.exec_h == 0
    adv["static"] = (adv.exec_h == 1) & (adv.pass_4d_h == 0)
    adv["flag"] = adv.runtime | adv.static
    adv["wrong"] = adv.acc_h == 0
    rows = []
    for case, g in list(adv.groupby("case")) + [("all", adv)]:
        def pr(mask):
            n = int(mask.sum()); tp = int((mask & g.wrong).sum())
            return n, tp, n - tp, (tp / n * 100 if n else float("nan"))
        n_rt, tp_rt, fp_rt, p_rt = pr(g.runtime)
        n_st, tp_st, fp_st, p_st = pr(g.static)
        n_all, tp_all, fp_all, p_all = pr(g.flag)
        rows.append({"trap": TRAPS.get(case, "Overall"), "calls": len(g), "slm_correct": int((~g.wrong).sum()),
                     "runtime_flags": n_rt, "runtime_tp": tp_rt,
                     "static_flags": n_st, "static_tp": tp_st, "static_fp": fp_st,
                     "static_precision": p_st,
                     "all_flags": n_all, "all_tp": tp_all, "all_precision": p_all,
                     "errors_missed": int((g.wrong & ~g.flag).sum())})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "a2_per_trap.csv", index=False, lineterminator="\n")
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Trap (5 fixed questions $\times$ 10 calls) & SLM correct & Runtime flags (TP) & Static flags (TP/FP) & Static prec.\ (\%) & All-flag prec.\ (\%) & Errors missed \\",
             r"\midrule"]
    for r in t.itertuples():
        sp = "--" if r.static_precision != r.static_precision else f"{r.static_precision:.0f}"
        ap = "--" if r.all_precision != r.all_precision else f"{r.all_precision:.0f}"
        trap = r.trap.replace("->", TO_TEX)
        lines.append(f"{trap} & {r.slm_correct}/{r.calls} & {r.runtime_flags} ({r.runtime_tp}) & "
                     f"{r.static_flags} ({r.static_tp}/{r.static_fp}) & {sp} & {ap} & {r.errors_missed} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "a2_per_trap.tex").write_text("\n".join(lines) + "\n", newline="\n")
    return t


# ======================================================================= A3
def a3_tiers(fq, cv):
    rows = []
    for ds, df, specs in (("FinQA", fq, {"5 Two-tier cascade": ("pass_4d_h", False, False),
                                          "6a Exec-Only": ("exec_only_h", True, False),
                                          "6b full 4D": ("pass_4d_h", True, False),
                                          "6c 4D + topic gate": ("pass_4d_h", True, True)}),
                          ("ConvFinQA", cv, {"4a Exec-Only": ("exec_only_h", False, False),
                                             "4b full 4D": ("pass_4d_h", False, False)})):
        for name, (gate, t1, mat) in specs.items():
            p = policy(df, gate, tier1=t1, materiality=mat)
            tiers = np.array(p["tier"])
            for tier in ("T1_direct", "T2_accepted", "T3_escalated", "T3_materiality"):
                m = tiers == tier
                if not m.any():
                    continue
                rows.append({"dataset": ds, "config": name, "tier": tier, "queries": int(m.sum()),
                             "share_pct": m.mean() * 100, "correct": int(p["acc"][m].sum()),
                             "acc_pct": p["acc"][m].mean() * 100,
                             "haiku_cost_per_1k_logged": p["cost_h"][m].sum() / len(df) * 1000,
                             "sonnet_cost_per_1k_logged": p["cost_s"][m].sum() / len(df) * 1000})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "a3_per_tier.csv", index=False, lineterminator="\n")
    tl = [r"\begin{tabular}{llrrrr}", r"\toprule",
          r"Dataset & Policy / tier & Queries & Correct & Haiku \$/1k & Sonnet \$/1k \\", r"\midrule"]
    for r in t.itertuples():
        tl.append(f"{r.dataset} & {r.config} / {r.tier.replace('_', ' ')} & {r.queries} & {r.correct} & "
                  f"{r.haiku_cost_per_1k_logged:.2f} & {r.sonnet_cost_per_1k_logged:.2f} \\\\")
    (OUT / "a3_per_tier.tex").write_text("\n".join(tl + [r"\bottomrule", r"\end{tabular}"]) + "\n", newline="\n")

    # Row 5 vs Row 6b: they differ only on Tier-1 boolean queries
    p5, p6 = policy(fq, "pass_4d_h", tier1=False), policy(fq, "pass_4d_h")
    diff = np.where(np.array(p5["tier"]) != np.array(p6["tier"]))[0]
    detail = fq.iloc[diff][["qid", "question", "acc_h_dir", "acc_h_sbx", "acc_s_hyb", "pass_4d_h",
                            "cost_h_dir", "cost_h_sbx", "cost_s_hyb"]]
    detail.to_csv(OUT / "a3_row5_vs_row6b.csv", index=False, lineterminator="\n")
    note = (f"Row 5 and Row 6b differ on {len(diff)} of {len(fq)} queries (the Tier-1 boolean ones). "
            f"Accuracy {p5['acc'].sum():.0f} vs {p6['acc'].sum():.0f}; "
            f"cost/1k (logged) {cost_per_1k(p5,'logged'):.4f} vs {cost_per_1k(p6,'logged'):.4f}; "
            f"escalation {p5['esc'].mean()*100:.2f}% vs {p6['esc'].mean()*100:.2f}%. "
            "The difference is below the 2-decimal rounding in Table II.")
    (OUT / "a3_row5_vs_row6b.txt").write_text(note + "\n", newline="\n")
    return t, note


# ======================================================================= A4
def a4_ablation(fq, cv):
    def recompute(df, pct_cap=5.0, scale_rule=True, use_evid=True, use_unit=True, use_sem=True):
        flags = df.flags_h.apply(json.loads)
        out = []
        for r, f in zip(df.itertuples(), flags):
            if not f.get("V_exec", False):
                out.append(0); continue
            code = r.code_h if isinstance(r.code_h, str) else ""
            res = float(r.pred_h_sbx)
            ok = True
            if use_evid and not f.get("V_evid", True):
                ok = False
            if use_unit and not v_unit(r.question, res, code, pct_cap, scale_rule):
                ok = False
            if use_sem and not v_sem(r.question, code):
                ok = False
            out.append(int(ok))
        return np.array(out)

    # sanity: the reimplementation must reproduce the logged pass_4d_h
    checks = {}
    for ds, df in (("FinQA", fq), ("ConvFinQA", cv)):
        if "code_h" in df.columns:
            checks[ds] = int((recompute(df) == df.pass_4d_h.values).sum())

    variants = [
        ("Exec-only (no static checks)", dict(use_evid=False, use_unit=False, use_sem=False)),
        ("Full 4D (as reported, cap 5.0)", {}),
        ("Leave out V_evid", dict(use_evid=False)),
        ("Leave out V_unit", dict(use_unit=False)),
        ("Leave out V_sem", dict(use_sem=False)),
        ("V_unit scale rule only (no % cap)", dict(pct_cap=None)),
        ("V_unit % cap only (no scale rule)", dict(scale_rule=False)),
    ] + [(f"V_unit % cap = {c:g}", dict(pct_cap=c)) for c in (1.0, 2.0, 10.0, 100.0)]

    rows = []
    for ds, df, t1 in (("FinQA", fq, True),):  # ConvFinQA fixed150 has no code column
        ok = df.acc_h_sbx.values == 1
        ex = df.exec_only_h.values == 1
        for name, kw in variants:
            gate = recompute(df, **kw)
            d2 = df.copy(); d2["gate"] = gate
            p = policy(d2, "gate", tier1=t1)
            static = ex & (gate == 0)
            tp = int((static & ~ok).sum()); n = int(static.sum())
            rows.append({"dataset": ds, "variant": name, "static_flags": n, "static_tp": tp,
                         "static_precision": tp / n * 100 if n else float("nan"),
                         "static_recall_runnable_errors": tp / max(int((ex & ~ok).sum()), 1) * 100,
                         "escalation_pct": p["esc"].mean() * 100,
                         "accuracy_pct": p["acc"].mean() * 100, "correct": int(p["acc"].sum()),
                         "cost_per_1k_logged": cost_per_1k(p, "logged"),
                         "cost_per_1k_paper_rates": cost_per_1k(p, "paper_4_5_rates")})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "a4_static_check_ablation.csv", index=False, lineterminator="\n")
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Variant (FinQA, $n=300$) & Static flags & Prec.\ (\%) & Recall (\%) & Acc.\ (\%) & Esc.\ (\%) \\",
             r"\midrule"]
    for r in t.itertuples():
        pr = "--" if r.static_precision != r.static_precision else f"{r.static_precision:.1f}"
        variant = r.variant.replace("%", PCT_TEX).replace("_", US_TEX)
        lines.append(f"{variant} & {r.static_flags} & {pr} & "
                     f"{r.static_recall_runnable_errors:.1f} & {r.accuracy_pct:.1f} & {r.escalation_pct:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "a4_static_check_ablation.tex").write_text("\n".join(lines) + "\n", newline="\n")
    return t, checks


# ======================================================================= A5
CURRENT = r"\b(?:capital adequacy|tier 1|debt-to-equity|leverage|covenant|solvency|liquidity|impairment|net loss|regulatory|allowance for credit|provision)\b"
EXPANDED_EXTRA = (r"\b(?:gearing|cet1|common equity tier|capital ratio|risk[- ]weighted|going concern|write[- ]?(?:down|off)s?|"
                  r"default|delinquen\w*|non[- ]?performing|charge[- ]?offs?|interest coverage|debt service|"
                  r"credit loss(?:es)?|loan loss(?:es)?|restructuring|contingen\w*|litigation|restat\w*)\b")


def a5_materiality(fq, dev, cv):
    rows = []
    for ds, df in (("FinQA test", fq), ("FinQA dev", dev), ("ConvFinQA", cv)):
        if "question" not in df.columns:
            continue
        q = df.question.fillna("").str.lower()
        cur = q.str.contains(CURRENT, regex=True)
        exp = cur | q.str.contains(EXPANDED_EXTRA, regex=True)
        r = {"dataset": ds, "n": len(df), "current_hits": int(cur.sum()), "expanded_hits": int(exp.sum())}
        if "acc_s_hyb" in df.columns and exp.any():
            r["expanded_slm_pot_correct"] = int(df.acc_h_sbx[exp].sum())
            r["expanded_frontier_correct"] = int(df.acc_s_hyb[exp].sum())
            a = df.acc_s_hyb[exp].values; b = df.acc_h_sbx[exp].values
            w, l = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
            r["frontier_wins_losses"] = f"{w}/{l}"
            r["mcnemar_p"] = stats.binomtest(min(w, l), w + l).pvalue if w + l else 1.0
        rows.append(r)
        df_hits = df.loc[exp & ~cur, ["qid", "question"]]
        df_hits.to_csv(OUT / f"a5_new_hits_{ds.replace(' ', '_').lower()}.csv", index=False, lineterminator="\n")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "a5_materiality_coverage.csv", index=False, lineterminator="\n")
    return t


# ======================================================================= A6
def a6_costs(fq, cv):
    rows = []
    for ds, df, cfgs in (
        ("FinQA", fq, {"1 SLM direct": single(fq.acc_h_dir, fq.cost_h_dir, fq.lat_h_dir, "h"),
                       "2 SLM+PoT": single(fq.acc_h_sbx, fq.cost_h_sbx, fq.lat_h_sbx, "h"),
                       "3 Frontier BM25": single(fq.acc_s_bm25, fq.cost_s_bm25, fq.lat_s_bm25, "s"),
                       "4 Frontier hybrid (ref)": single(fq.acc_s_hyb, fq.cost_s_hyb, fq.lat_s_hyb, "s"),
                       "5 Cascade": policy(fq, "pass_4d_h", tier1=False),
                       "6a Exec-Only": policy(fq, "exec_only_h"), "6b full 4D": policy(fq, "pass_4d_h"),
                       "6c 4D + gate": policy(fq, "pass_4d_h", materiality=True)}),
        ("ConvFinQA", cv, {"1 SLM direct": single(cv.acc_h_dir, cv.cost_h_dir, cv.lat_h_dir, "h"),
                           "2 SLM+PoT": single(cv.acc_h_sbx, cv.cost_h_sbx, cv.lat_h_sbx, "h"),
                           "3 Frontier hybrid (ref)": single(cv.acc_s_hyb, cv.cost_s_hyb, cv.lat_s_hyb, "s"),
                           "4a Exec-Only": policy(cv, "exec_only_h", tier1=False),
                           "4b full 4D": policy(cv, "pass_4d_h", tier1=False)})):
        ref = [k for k in cfgs if "(ref)" in k][0]
        for name, p in cfgs.items():
            r = {"dataset": ds, "config": name, "acc_pct": p["acc"].mean() * 100,
                 "lat_mean": p["lat"].mean(), "lat_p95": np.percentile(p["lat"], 95),
                 "esc_pct": p["esc"].mean() * 100}
            for sch in RESCALE:
                c, cr = cost_per_1k(p, sch), cost_per_1k(cfgs[ref], sch)
                r[f"cost_1k_{sch}"] = c
                r[f"saving_pct_{sch}"] = (1 - c / cr) * 100
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "a6_costs_two_schedules.csv", index=False, lineterminator="\n")
    cl = [r"\begin{tabular}{llrrrrr}", r"\toprule",
          r"Dataset & Configuration & Acc.\ (\%) & Esc.\ (\%) & \$/1k & Saving (\%) & Latency (s) \\",
          r"\midrule"]
    for r in t.itertuples():
        cl.append(f"{r.dataset} & {r.config} & {r.acc_pct:.1f} & {r.esc_pct:.1f} & {r.cost_1k_logged:.2f} & "
                  f"{r.saving_pct_logged:.1f} & {r.lat_mean:.2f} / {r.lat_p95:.2f} " + ROW_END)
    (OUT / "a6_costs.tex").write_text("\n".join(cl + [r"\bottomrule", r"\end{tabular}"]) + "\n", newline="\n")
    return t


# ======================================================================= A7
PAPER = {  # values as printed in the submitted paper (Paper 8)
    ("FinQA", "6c accuracy %"): 73.7,
    ("FinQA", "6b TOST p (vs hybrid, 5pp)"): 0.0001,
    ("FinQA", "Baseline 2 TOST p"): 0.0012,
    ("FinQA", "6b 90% CI low"): -1.87,
    ("FinQA", "6b 90% CI high"): 2.53,
    ("FinQA", "Frontier hybrid cost $/1k"): 21.79,
    ("FinQA", "6a cost $/1k"): 8.74,
    ("ConvFinQA", "4b 95% CI"): "[57.3, 74.0]",
}


def a7_consistency(fq, cv, a1, a6):
    g = lambda ds, cfg, ref: a1[(a1.dataset == ds) & (a1.config == cfg) & (a1.reference == ref)].iloc[0]
    rows = [
        ("FinQA", "6c accuracy %", PAPER[("FinQA", "6c accuracy %")],
         round(policy(fq, "pass_4d_h", materiality=True)["acc"].mean() * 100, 1)),
        ("FinQA", "6b TOST p (vs hybrid, 5pp)", 0.0001, round(g("FinQA", "6b FinCop full 4D", "Frontier+PoT (hybrid)").tost_5pp, 4)),
        ("FinQA", "Baseline 2 TOST p", 0.0012, round(g("FinQA", "2 SLM+PoT (no fallback)", "Frontier+PoT (hybrid)").tost_5pp, 4)),
        ("FinQA", "6b 90% CI (pp)", "[-1.87, +2.53]",
         "[{:+.2f}, {:+.2f}]".format(g("FinQA", "6b FinCop full 4D", "Frontier+PoT (hybrid)").lo90,
                                      g("FinQA", "6b FinCop full 4D", "Frontier+PoT (hybrid)").hi90)),
        ("FinQA", "Frontier hybrid cost $/1k (logged)", 21.79,
         round(a6[(a6.dataset == "FinQA") & (a6.config == "4 Frontier hybrid (ref)")].cost_1k_logged.iloc[0], 2)),
        ("FinQA", "6a saving % (logged costs)", 59.9,
         round(a6[(a6.dataset == "FinQA") & (a6.config == "6a Exec-Only")].saving_pct_logged.iloc[0], 1)),
        ("FinQA", "6a saving % (paper 4.5 rates)", 59.9,
         round(a6[(a6.dataset == "FinQA") & (a6.config == "6a Exec-Only")].saving_pct_paper_4_5_rates.iloc[0], 1)),
    ]
    t = pd.DataFrame(rows, columns=["dataset", "quantity", "paper", "repository"])
    t.to_csv(OUT / "a7_paper_vs_repo.csv", index=False, lineterminator="\n")
    return t


# ======================================================================= A9
TAU_GRID = (0.20, 0.35, 0.50, 0.65, 0.80, 1.00)  # grid stated in the paper


def a9_dev_tuning(dev):
    """Dev tuning with the reported routing (boolean-prefix Tier 1, full 4D gate, tau gates on U(q)).

    Objective as stated in the paper: Acc(%) - 3.0 * Cost($/1k, logged prices)."""
    rows = []
    for tau in TAU_GRID:
        a, c = [], []
        for r in dev.itertuples():
            u = min(1.0, r.ent + 0.25 * r.i_flag)
            if is_boolean(r.question) and u <= tau and r.i_flag == 0:
                a.append(r.acc_h_dir); c.append(r.cost_h_dir)
            elif u <= tau:
                ok = r.pass_4d_h == 1
                a.append(r.acc_h_sbx if ok else r.acc_s_hyb); c.append(r.cost_h_sbx if ok else r.cost_h_sbx + r.cost_s_hyb)
            else:
                a.append(r.acc_s_hyb); c.append(r.cost_s_hyb)
        acc, cost = np.mean(a) * 100, np.mean(c) * 1000
        rows.append({"tau": tau, "dev_acc_pct": acc, "dev_cost_per_1k": cost, "objective": acc - 3.0 * cost})
    t = pd.DataFrame(rows)
    best = t.loc[t.objective.idxmax()]
    t["selected"] = t.tau == best.tau
    t["dominates_all"] = bool((t.dev_acc_pct <= best.dev_acc_pct).all() and (t.dev_cost_per_1k >= best.dev_cost_per_1k).all())
    t.to_csv(OUT / "a9_dev_tuning.csv", index=False, lineterminator="\n")
    return t


# ====================================================================== A10
def a10_routellm(fq):
    """RouteLLM-BERT vs FinCop on the same queries (needs revision/out/router_scores_routellm.csv).

    router_baselines.py escalates the top-k test scores (threshold set on dev); the realised k is
    read back from router_baselines.csv so this paired comparison uses exactly the same queries."""
    from sklearn.metrics import roc_auc_score
    sc_path, rb_path = OUT / "router_scores_routellm.csv", OUT / "router_baselines.csv"
    if not sc_path.exists() or not rb_path.exists():
        return None
    sc, rb = pd.read_csv(sc_path), pd.read_csv(rb_path)
    if list(sc.qid) != list(fq.qid):
        raise SystemExit("router_scores_routellm.csv does not match the FinQA test order")
    order = np.argsort(-sc.routellm_bert.values, kind="stable")
    wrong = (fq.acc_h_sbx == 0).values
    rows = []
    for label, gate in (("exec-only", "exec_only_h"), ("full 4D", "pass_4d_h")):
        row = rb[rb.router.str.startswith("RouteLLM") & rb.router.str.contains(label, regex=False)]
        if row.empty:
            continue
        k = int(round(row.escalation_pct.iloc[0] / 100 * len(fq)))
        e = np.zeros(len(fq), bool); e[order[:k]] = True
        fin_e = (fq[gate] == 0).values
        r = np.where(e, fq.acc_s_hyb, fq.acc_h_sbx); f = np.where(fin_e, fq.acc_s_hyb, fq.acc_h_sbx)
        b, c = int(((f == 1) & (r == 0)).sum()), int(((f == 0) & (r == 1)).sum())
        rows.append({"operating_point": label, "fincop_escalated": int(fin_e.sum()),
                     "fincop_escalated_errors": int((fin_e & wrong).sum()), "fincop_correct": int(f.sum()),
                     "routellm_escalated": k, "routellm_escalated_errors": int((e & wrong).sum()),
                     "routellm_correct": int(r.sum()), "fincop_wins": b, "routellm_wins": c,
                     "mcnemar_p": stats.binomtest(min(b, c), b + c).pvalue if b + c else 1.0,
                     "auroc_routellm_vs_haiku_error": roc_auc_score(wrong.astype(int), sc.routellm_bert)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "a10_routellm_vs_fincop.csv", index=False, lineterminator="\n")
    return t


# ====================================================================== A11
def a11_selfconf(fq, dev):
    """Self-confidence router vs FinCop on the same queries, plus how well the confidence predicts
    and is calibrated to small-model errors on runnable programs (crashes are trivially errors)."""
    from sklearn.metrics import roc_auc_score
    sys.path.insert(0, str(ROOT / "revision" / "experiments"))
    from routing import escalate_top, selfconf_scores
    cache = OUT / "router_scores_selfconf.csv"
    if not cache.exists():
        return None, None
    sc = pd.read_csv(cache, keep_default_na=False)
    if "raw" not in sc.columns:
        return None, None
    c_dev, c_test, _, n_bad = selfconf_scores(sc, dev.qid, fq.qid)
    wrong = (fq.acc_h_sbx == 0).values
    runnable = (fq.exec_only_h == 1).values
    rows = []
    for label, gate in (("exec-only", "exec_only_h"), ("full 4D", "pass_4d_h")):
        fin_e = (fq[gate] == 0).values
        _, (thr, tf) = escalate_top(-c_dev, rate=fin_e.mean())
        e, _ = escalate_top(-c_test, threshold=thr, tie_frac=tf)
        r = np.where(e, fq.acc_s_hyb, fq.acc_h_sbx); f = np.where(fin_e, fq.acc_s_hyb, fq.acc_h_sbx)
        b, c = int(((f == 1) & (r == 0)).sum()), int(((f == 0) & (r == 1)).sum())
        rows.append({"operating_point": label, "fincop_escalated": int(fin_e.sum()),
                     "fincop_escalated_errors": int((fin_e & wrong).sum()), "fincop_correct": int(f.sum()),
                     "selfconf_escalated": int(e.sum()), "selfconf_escalated_errors": int((e & wrong).sum()),
                     "selfconf_correct": int(r.sum()), "selfconf_escalated_crashed": int((e & ~runnable).sum()),
                     "selfconf_escalated_runnable": int((e & runnable).sum()),
                     "selfconf_escalated_runnable_errors": int((e & runnable & wrong).sum()),
                     "fincop_wins": b, "selfconf_wins": c,
                     "mcnemar_p": stats.binomtest(min(b, c), b + c).pvalue if b + c else 1.0})
    t = pd.DataFrame(rows)
    conf_r, wrong_r = c_test[runnable], wrong[runnable]
    bins = np.clip((conf_r * 5).astype(int), 0, 4)
    ece = sum(abs(conf_r[bins == k].mean() - (1 - wrong_r[bins == k]).mean()) * (bins == k).mean()
              for k in range(5) if (bins == k).any())
    cal = {"runnable_programs": int(runnable.sum()), "unreadable_replies_all_splits": n_bad,
           "auroc_low_conf_vs_error": roc_auc_score(wrong_r.astype(int), -conf_r),
           "mean_confidence": conf_r.mean(), "actual_accuracy": 1 - wrong_r.mean(), "ece_5bin": ece}
    t.to_csv(OUT / "a11_selfconf_vs_fincop.csv", index=False, lineterminator="\n")
    pd.DataFrame([cal]).to_csv(OUT / "a11_selfconf_calibration.csv", index=False, lineterminator="\n")
    return t, cal


# ====================================================================== A12
FB_MODES = (("gold_pages", "Evidence pages given"), ("oracle_filing", "BM25 within the gold filing"),
            ("multi_filing", "BM25 across all filings"))


def a12_financebench():
    """FinanceBench (numeric-answer questions): FinCop vs frontier per retrieval condition, and whether
    the small model's abstentions (result = None) coincide with the evidence page being absent."""
    path = OUT / "financebench" / "financebench_rows.csv"
    if not path.exists():
        return None
    r = pd.read_csv(path)
    n = r[r.numeric]
    rows = []
    for mode, label in FB_MODES:
        g = n[n["mode"] == mode]
        if g.empty:
            continue
        for gate, gname in (("exec_only_h", "exec-only"), ("pass_4d_h", "full 4D")):
            e = (g[gate] == 0).values
            f = np.where(e, g.acc_s, g.acc_h); s = g.acc_s.values
            cost_f = (g.cost_h + np.where(e, g.cost_s, 0)).mean() * 1000
            b, c = int(((f == 1) & (s == 0)).sum()), int(((f == 0) & (s == 1)).sum())
            hit = (g["recall_page@5"] == 1).values
            ab = g.abstain_h.astype(bool).values
            rows.append({
                "mode": mode, "condition": label, "gate": gname, "n": len(g),
                "slm_acc": g.acc_h.mean() * 100, "frontier_acc": s.mean() * 100, "fincop_acc": f.mean() * 100,
                "fincop_correct": int(f.sum()), "frontier_correct": int(s.sum()),
                "escalation_pct": e.mean() * 100, "slm_cost_1k": g.cost_h.mean() * 1000,
                "frontier_cost_1k": g.cost_s.mean() * 1000, "fincop_cost_1k": cost_f,
                "saving_vs_frontier_pct": (1 - cost_f / (g.cost_s.mean() * 1000)) * 100,
                "fincop_wins": b, "frontier_wins": c,
                "mcnemar_p": stats.binomtest(min(b, c), b + c).pvalue if b + c else 1.0,
                "recall_doc5": g["recall_doc@5"].mean() * 100, "recall_page5": hit.mean() * 100,
                "page_hits": int(hit.sum()), "page_misses": int((~hit).sum()),
                "slm_abstain_when_hit": int((ab & hit).sum()), "slm_abstain_when_miss": int((ab & ~hit).sum()),
                "slm_abstentions": int(ab.sum()), "abstentions_escalated": int((ab & e).sum()),
                "frontier_abstentions": int(g.abstain_s.sum()),
                "frontier_correct_without_gold_doc": int(((g["recall_doc@5"] == 0) & (g.acc_s == 1)).sum()),
                "gold_doc_misses": int((g["recall_doc@5"] == 0).sum()),
                "frontier_truncated": int((g.stop_reason_s == "max_tokens").sum()),
            })
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "a12_financebench.csv", index=False, lineterminator="\n")
    ex = t[t.gate == "exec-only"]
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"Condition ($n=" + str(int(ex.n.iloc[0])) + r"$ numeric) & Page R@5 & SLM & Frontier & FinCop & Esc.\ (\%) & FinCop \$/1k & Frontier \$/1k \\",
             r"\midrule"]
    for x in ex.itertuples():
        lines.append(f"{x.condition} & {x.recall_page5:.1f} & {x.slm_acc:.1f} & {x.frontier_acc:.1f} & {x.fincop_acc:.1f} & "
                     f"{x.escalation_pct:.1f} & {x.fincop_cost_1k:.2f} & {x.frontier_cost_1k:.2f} " + ROW_END)
    (OUT / "a12_financebench.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n", newline="\n")
    return t


# ======================================================================= A8
def a8_mutation_table():
    mu = pd.read_csv(ROOT / "mutation_summary.csv")
    mu = mu[mu.n > 0]
    pct = lambda x: x.split("(")[1].split(",")[0]
    lines = []
    for r in mu.itertuples():
        name = r.operator.replace("_", r"\_")
        ev, un, se, an = (pct(x).replace("%", PCT_TEX) for x in (r.V_evid, r.V_unit, r.V_sem, r.any_static))
        lines.append(f"{name} & {r.n} & {ev} & {un} & {se} & {an} " + ROW_END)
    head = [r"\begin{tabular}{lrrrrr}", r"\toprule",
            r"Mutation & $n$ & $V_\mathrm{evid}$ & $V_\mathrm{unit}$ & $V_\mathrm{sem}$ & Any static \\", r"\midrule"]
    (OUT / "a8_mutation.tex").write_text("\n".join(head + lines + [r"\bottomrule", r"\end{tabular}"]) + "\n", newline="\n")
    return mu


def main():
    fq, dev, cv, adv = load()
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    a1 = a1_noninferiority(fq, cv)
    print("== A1 non-inferiority\n", a1[["dataset", "reference", "config", "acc", "diff", "lo90", "hi90",
                                         "tost_2pp", "tost_3pp", "tost_5pp", "wins", "losses"]].round(4).to_string(index=False))
    print("\n== A2 per-trap\n", a2_traps(adv).round(1).to_string(index=False))
    a3, note = a3_tiers(fq, cv)
    print("\n== A3 per-tier\n", a3.round(3).to_string(index=False), "\n", note)
    a4, checks = a4_ablation(fq, cv)
    print("\n== A4 ablation (reimplementation reproduces logged pass_4d_h on", checks, "queries)\n",
          a4.round(2).to_string(index=False))
    print("\n== A5 materiality coverage\n", a5_materiality(fq, dev, cv).to_string(index=False))
    a6 = a6_costs(fq, cv)
    print("\n== A6 costs\n", a6.round(2).to_string(index=False))
    print("\n== A7 paper vs repository\n", a7_consistency(fq, cv, a1, a6).to_string(index=False))
    a8_mutation_table()
    print("\n== A9 dev tuning\n", a9_dev_tuning(dev).round(2).to_string(index=False))
    a10 = a10_routellm(fq)
    if a10 is not None:
        print("\n== A10 RouteLLM vs FinCop (paired)\n", a10.round(3).to_string(index=False))
    a11, cal = a11_selfconf(fq, dev)
    if a11 is not None:
        print("\n== A11 self-confidence vs FinCop (paired)\n", a11.round(3).to_string(index=False))
        print("   calibration on runnable test programs:", {k: round(v, 3) for k, v in cal.items()})
    a12 = a12_financebench()
    if a12 is not None:
        print("\n== A12 FinanceBench (numeric questions)\n", a12.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
