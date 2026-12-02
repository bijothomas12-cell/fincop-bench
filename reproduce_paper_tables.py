"""Reproduce every number in the FinCop paper from the logged run outputs.

Inputs (repository root): fincop_v2_finqa_test300.csv, fincop_v2_dev.csv,
fincop_v2_convfinqa_fixed150.csv, fincop_adversarial_stress50.csv.
Outputs: printed tables + fincop_audit_chain_finqa_n300.jsonl
(hash-chained audit records serialised post hoc from the logged outputs).

Costs are the per-call USD costs logged at run time from API token usage at
Claude Haiku 5.5 ($0.10/$0.50 per 1M input/output tokens, prompts <=100K)
and Claude Sonnet 5.5 ($2/$10) list prices.
"""
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
BOOL_PREFIXES = ("did ", "was ", "were ", "is ", "are ", "does ", "do ", "has ", "have ")
RNG = np.random.default_rng(42)


def is_boolean(q):
    return str(q).strip().lower().startswith(BOOL_PREFIXES)


def policy(df, gate, tier1=True, materiality=False):
    """FinCop routing as implemented in analyze_saved_csvs.py (tau* = 1.0)."""
    out = []
    for r in df.itertuples():
        i_flag = getattr(r, "i_flag", 0)
        if materiality and i_flag == 1:
            out.append((r.acc_s_hyb, r.cost_s_hyb, r.lat_s_hyb, 1, "T3_materiality"))
        elif tier1 and "question" in df.columns and is_boolean(r.question) and i_flag == 0:
            out.append((r.acc_h_dir, r.cost_h_dir, r.lat_h_dir, 0, "T1_direct"))
        elif getattr(r, gate) == 1:
            out.append((r.acc_h_sbx, r.cost_h_sbx, r.lat_h_sbx, 0, "T2_accepted"))
        else:
            out.append((r.acc_s_hyb, r.cost_h_sbx + r.cost_s_hyb, r.lat_h_sbx + r.lat_s_hyb, 1, "T3_escalated"))
    a, c, l, e, t = zip(*out)
    return np.array(a, float), np.array(c), np.array(l), np.array(e), list(t)


def boot_ci(a, n=5000):
    m = [RNG.choice(a, len(a), replace=True).mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5]) * 100


def paired(a, ref, margin=0.05):
    diff = a - ref
    m, se, dof = diff.mean(), stats.sem(diff), len(diff) - 1
    b = int(((a == 1) & (ref == 0)).sum())
    c = int(((a == 0) & (ref == 1)).sum())
    mc = stats.binomtest(min(b, c), b + c).pvalue if b + c else 1.0
    if se == 0:
        return m, (m, m), float("nan"), mc, b, c
    tost = max(1 - stats.t.cdf((m + margin) / se, dof), stats.t.cdf((m - margin) / se, dof))
    ci90 = stats.t.interval(0.90, dof, loc=m, scale=se)
    return m, ci90, tost, mc, b, c


def report(name, a, c, l, e, ref, ref_cost):
    lo, hi = boot_ci(a)
    m, ci90, tost, mc, b, cc = paired(a, ref)
    print(f"{name:34s} acc={a.mean()*100:5.1f} ({int(a.sum())}) CI95=[{lo:.1f}, {hi:.1f}] "
          f"McNemar={mc:.3f} TOST={tost:.4f} diff={m*100:+.2f} CI90=[{ci90[0]*100:+.2f}, {ci90[1]*100:+.2f}] "
          f"cost/1k=${c.mean()*1000:.2f} save={(1-c.mean()/ref_cost)*100:5.1f}% "
          f"lat={l.mean():.2f}/{np.percentile(l, 95):.2f}s esc={e.mean()*100:.1f}%")


def main():
    fq = pd.read_csv(f"{ROOT}/fincop_v2_finqa_test300.csv", float_precision="round_trip")
    dev = pd.read_csv(f"{ROOT}/fincop_v2_dev.csv", float_precision="round_trip")
    cv = pd.read_csv(f"{ROOT}/fincop_v2_convfinqa_fixed150.csv", float_precision="round_trip")
    adv = pd.read_csv(f"{ROOT}/fincop_adversarial_stress50.csv", float_precision="round_trip")
    n, z, o = len(fq), np.zeros(len(fq)), np.ones(len(fq))

    print("== Dev tuning (n=%d): util = acc - 3.0 * cost_per_query" % len(dev))
    for tau in (0.40, 0.55, 0.70, 0.80, 0.90, 1.00):
        # entropy gate never binds at tau=1.0; for tau<1 queries with U_eff>tau go straight to Tier 3
        a, c = [], []
        for r in dev.itertuples():
            u = min(1.0, r.ent + 0.25 * r.i_flag)
            if is_boolean(r.question) and u <= tau and r.i_flag == 0:
                a.append(r.acc_h_dir); c.append(r.cost_h_dir)
            elif u <= tau:
                ok = r.pass_4d_h == 1
                a.append(r.acc_h_sbx if ok else r.acc_s_hyb)
                c.append(r.cost_h_sbx if ok else r.cost_h_sbx + r.cost_s_hyb)
            else:
                a.append(r.acc_s_hyb); c.append(r.cost_s_hyb)
        print(f"  tau={tau:.2f} acc={np.mean(a)*100:.1f} cost/1k=${np.mean(c)*1000:.2f} util={np.mean(a)-3*np.mean(c):.4f}")

    print("\n== FinQA test (n=%d)  recall@5 BM25=%.1f%% hybrid=%.1f%%" % (n, fq.recall_bm25.mean()*100, fq.recall_hyb.mean()*100))
    ref, refc = fq.acc_s_hyb.values, fq.cost_s_hyb.mean()
    report("1 SLM direct", fq.acc_h_dir.values, fq.cost_h_dir.values, fq.lat_h_dir.values, z, ref, refc)
    report("2 SLM+PoT (no fallback)", fq.acc_h_sbx.values, fq.cost_h_sbx.values, fq.lat_h_sbx.values, z, ref, refc)
    report("3 Frontier+PoT (BM25)", fq.acc_s_bm25.values, fq.cost_s_bm25.values, fq.lat_s_bm25.values, o, ref, refc)
    report("4 Always-Frontier+PoT (hybrid)", ref, fq.cost_s_hyb.values, fq.lat_s_hyb.values, o, ref, refc)
    report("5 Two-tier cascade (no Tier 1)", *policy(fq, "pass_4d_h", tier1=False)[:4], ref, refc)
    p6a, p6b, p6c = policy(fq, "exec_only_h"), policy(fq, "pass_4d_h"), policy(fq, "pass_4d_h", materiality=True)
    report("6a FinCop Exec-Only", *p6a[:4], ref, refc)
    report("6b FinCop full 4D", *p6b[:4], ref, refc)
    report("6c FinCop 4D + materiality", *p6c[:4], ref, refc)
    for nm, p in (("6a", p6a), ("6b", p6b)):
        _, _, _, mc, b, c = paired(p[0], fq.acc_h_sbx.values)
        print(f"  {nm} vs Baseline 2: wins {b} vs {c}, McNemar p={mc:.4f}")
    tiers = pd.DataFrame({"tier": p6b[4], "acc": p6b[0]})
    print("  6b tiers:", tiers.groupby("tier").acc.agg(["count", "sum"]).to_dict("index"))
    mat = fq.i_flag == 1
    print(f"  materiality subset n={mat.sum()}: SLM+PoT {int(fq.acc_h_sbx[mat].sum())}, Frontier(hybrid) {int(fq.acc_s_hyb[mat].sum())}")

    print("\n== 4D disaggregation on FinQA SLM PoT programs")
    ok, ex, p4 = fq.acc_h_sbx == 1, fq.exec_only_h == 1, fq.pass_4d_h == 1
    st = ex & ~p4
    print(f"  accepted {p4.sum()} acc {ok[p4].mean()*100:.1f}; runtime fail {(~ex).sum()} correct {ok[~ex].sum()}; "
          f"static-only {st.sum()} correct {ok[st].sum()}; Fisher p={stats.fisher_exact([[(~ok[st]).sum(), ok[st].sum()], [(~ok[p4]).sum(), ok[p4].sum()]])[1]:.3f}; "
          f"runnable base error {(~ok[ex]).mean()*100:.1f}%")
    flags = fq.flags_h.apply(json.loads)
    for k in ("V_evid", "V_unit", "V_sem"):
        m = ex & flags.apply(lambda x, k=k: not x.get(k, True))
        tp, fp = int((~ok[m]).sum()), int(ok[m].sum())
        rest = ex & ~m
        p = stats.fisher_exact([[tp, fp], [(~ok[rest]).sum(), ok[rest].sum()]])[1]
        print(f"  {k}: flags {m.sum()} TP/FP {tp}/{fp} precision {tp/max(m.sum(),1)*100:.1f}% Fisher p={p:.3f}")
    for nm, g in (("Exec-Only", "exec_only_h"), ("full 4D", "pass_4d_h")):
        esc = np.array([not is_boolean(q) for q in fq.question]) & (fq[g] == 0).values
        f3 = fq.loc[esc, "flags_sh"].apply(json.loads).apply(lambda x: not (x and all(x.values())))
        print(f"  {nm}: escalated {esc.sum()}, Tier-3 program also fails 4D (ABSTAIN) {int(f3.sum())}, "
              f"of which best-effort correct {int(fq.loc[esc, 'acc_s_hyb'][f3.values].sum())}")
    print(f"  AUROC(U(q) -> SLM PoT error) FinQA={roc_auc_score(1 - fq.acc_h_sbx, fq.ent):.3f}")

    print("\n== ConvFinQA validation (n=%d distinct conversations)  recall@5 BM25=%.1f%% hybrid=%.1f%%"
          % (len(cv), cv.recall_bm25.mean()*100, cv.recall_hyb.mean()*100))
    ref, refc, z, o = cv.acc_s_hyb.values, cv.cost_s_hyb.mean(), np.zeros(len(cv)), np.ones(len(cv))
    report("1 SLM direct", cv.acc_h_dir.values, cv.cost_h_dir.values, cv.lat_h_dir.values, z, ref, refc)
    report("2 SLM+PoT (no fallback)", cv.acc_h_sbx.values, cv.cost_h_sbx.values, cv.lat_h_sbx.values, z, ref, refc)
    report("3 Always-Frontier+PoT (hybrid)", ref, cv.cost_s_hyb.values, cv.lat_s_hyb.values, o, ref, refc)
    c4a, c4b = policy(cv, "exec_only_h", tier1=False), policy(cv, "pass_4d_h", tier1=False)
    report("4a FinCop Exec-Only", *c4a[:4], ref, refc)
    report("4b FinCop full 4D", *c4b[:4], ref, refc)
    for nm, p in (("4a", c4a), ("4b", c4b)):
        _, _, _, mc, b, c = paired(p[0], cv.acc_h_sbx.values)
        print(f"  {nm} vs Baseline 2: wins {b} vs {c}, McNemar p={mc:.4f}")
    ok, ex, p4 = cv.acc_h_sbx == 1, cv.exec_only_h == 1, cv.pass_4d_h == 1
    st = ex & ~p4
    print(f"  accepted {p4.sum()} acc {ok[p4].mean()*100:.1f}; runtime fail {(~ex).sum()} correct {ok[~ex].sum()}; "
          f"static-only {st.sum()} correct {ok[st].sum()}; Fisher p={stats.fisher_exact([[(~ok[st]).sum(), ok[st].sum()], [(~ok[p4]).sum(), ok[p4].sum()]])[1]:.3f}")
    print(f"  AUROC(U(q) -> SLM PoT error) ConvFinQA={roc_auc_score(1 - cv.acc_h_sbx, cv.ent):.3f}")

    print("\n== Adversarial suite (5 fixed cases x 10 repeated calls)")
    adv["static"] = (adv.exec_h == 1) & (adv.pass_4d_h == 0)
    adv["fin_exec"] = np.where(adv.exec_h == 1, adv.acc_h, adv.acc_s)
    adv["fin_4d"] = np.where(adv.pass_4d_h == 1, adv.acc_h, adv.acc_s)
    g = adv.groupby("case").agg(slm=("acc_h", "sum"), runtime=("exec_h", lambda x: int((x == 0).sum())),
                                static=("static", "sum"), fin_exec=("fin_exec", "sum"), fin_4d=("fin_4d", "sum"), frt=("acc_s", "sum"))
    g["static_tp"] = adv[adv.static].groupby("case").acc_h.apply(lambda x: int((x == 0).sum())).reindex(g.index, fill_value=0)
    print(g.to_string())
    print(f"  cost/1k: SLM ${adv.cost_h.mean()*1000:.3f}  Frontier ${adv.cost_s.mean()*1000:.3f}")

    # ---- Post-hoc hash-chained audit log for the reported FinQA policy (6b) ----
    prev = "0" * 64
    with open("fincop_audit_chain_finqa_n300.jsonl", "w") as fh:
        for r, tier in zip(fq.itertuples(), p6b[4]):
            if tier == "T1_direct":
                model, code, val, lits, status = "claude-haiku-5-5", None, None, [], "ACCEPTED_AUTO"
            elif tier == "T2_accepted":
                model, code, val, lits, status = "claude-haiku-5-5", r.code_h, json.loads(r.flags_h), json.loads(r.lits_h), "ACCEPTED_AUTO"
            else:
                fl = json.loads(r.flags_sh) if isinstance(r.flags_sh, str) else {}
                model, code, val, lits = "claude-sonnet-5-5", r.code_sh, fl, json.loads(r.lits_sh) if isinstance(r.lits_sh, str) else []
                status = "ESCALATED_ACCEPTED" if fl and all(fl.values()) else "ABSTAIN_HUMAN_REVIEW"
            pred = r.pred_s_hyb if tier.startswith("T3") else (r.pred_h_sbx if tier == "T2_accepted" else "DIRECT_TEXT")
            rec = {
                "01_qid": r.qid,
                "02_retrieved_doc_indices": json.loads(r.top_doc_ids),
                "03_extracted_literals": lits,
                "04_materiality_flag": int(r.i_flag),
                "05_model_id": model,
                "06_python_program": code if isinstance(code, str) else None,
                "07_validation": val,
                "08_outcome": {"tier": tier, "status": status,
                               "predicted_value": pred if isinstance(pred, str) else float(pred)},
                "09_prev_record_hash": prev,
            }
            digest = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
            rec["10_record_sha256"] = digest
            fh.write(json.dumps(rec) + "\n")
            prev = digest
    print("\nWrote fincop_audit_chain_finqa_n300.jsonl; chain head:", prev)


if __name__ == "__main__":
    main()