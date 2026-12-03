"""Empirical router baselines on the logged FinQA run (no new Haiku/Sonnet answers needed).

A router only decides WHO answers each query. Each logged row already holds
both outcomes (Haiku PoT: acc_h_sbx / cost_h_sbx; Sonnet PoT: acc_s_hyb /
cost_s_hyb), so any router can be scored exactly by replaying its decisions.
Routers are compared with FinCop at the SAME escalation rate (equal frontier
spend), with thresholds set on the dev split and frozen for test.

Routers
  random      expected accuracy of escalating a random p% (closed form)
  oracle      escalate exactly the queries Haiku got wrong (upper bound)
  routellm    RouteLLM BERT router, checkpoint routellm/bert_gpt4_augmented.
              Install with `pip install routellm` (no extras: the [serve,eval]
              extras pull in sglang/uvloop, which do not build on Windows).
              Local model; RouteLLM builds an OpenAI client at import time, so a
              placeholder OPENAI_API_KEY is set, but the BERT router never calls it.
  selfconf    FrugalGPT-style scorer: Haiku rates its own answer (needs
              ANTHROPIC_API_KEY and FINCOP_* env vars, see common.py).

    python -I revision/experiments/router_baselines.py [REPO_ROOT] [--routellm] [--selfconf]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("root", nargs="?", default=".")
ap.add_argument("--routellm", action="store_true")
ap.add_argument("--selfconf", action="store_true")
args = ap.parse_args()
ROOT = Path(args.root)
OUT = ROOT / "revision" / "out"
OUT.mkdir(parents=True, exist_ok=True)

BOOL_PREFIXES = ("did ", "was ", "were ", "is ", "are ", "does ", "do ", "has ", "have ")


def load(f):
    return pd.read_csv(ROOT / f, float_precision="round_trip")


test, dev = load("fincop_v2_finqa_test300.csv"), load("fincop_v2_dev.csv")


def replay(df, escalate):
    """Accuracy and logged cost of a cascade that escalates the boolean mask `escalate`.

    Matches FinCop's accounting: an escalated query pays Haiku PoT + Sonnet."""
    e = np.asarray(escalate, bool)
    acc = np.where(e, df.acc_s_hyb, df.acc_h_sbx).astype(float)
    cost = df.cost_h_sbx.values + np.where(e, df.cost_s_hyb.values, 0.0)
    return acc, cost


def escalate_top(scores, rate=None, threshold=None, tie_frac=1.0, seed=42):
    """Escalate queries whose 'needs frontier' score is highest.

    Calibration (rate given): threshold = k-th highest score; tie_frac = share of the queries tied
    at the threshold that must be escalated to hit exactly k. Application (threshold given): escalate
    every score above the threshold and a seeded random tie_frac of those equal to it. Without this,
    a scorer with few distinct values (e.g. self-reported confidence) escalates every tied query."""
    s = np.asarray(scores, float)
    if threshold is None:
        k = int(round(rate * len(s)))
        if k == 0:
            return np.zeros(len(s), bool), (np.inf, 0.0)
        threshold = np.sort(s)[::-1][k - 1]
        above, tied = int((s > threshold).sum()), int((s == threshold).sum())
        tie_frac = (k - above) / tied
    tied_mask = s == threshold
    pick = np.random.default_rng(seed).random(len(s)) < tie_frac
    return (s > threshold) | (tied_mask & pick), (threshold, tie_frac)


def summary(name, df, e, ref_acc):
    acc, cost = replay(df, e)
    d = acc - ref_acc
    b, c = int(((acc == 1) & (ref_acc == 0)).sum()), int(((acc == 0) & (ref_acc == 1)).sum())
    mc = stats.binomtest(min(b, c), b + c).pvalue if b + c else 1.0
    return {"router": name, "escalation_pct": np.mean(e) * 100, "accuracy_pct": acc.mean() * 100,
            "correct": int(acc.sum()), "cost_per_1k_logged": cost.mean() * 1000,
            "diff_vs_frontier_pp": d.mean() * 100, "mcnemar_vs_frontier": mc}


rows = []
ref = test.acc_s_hyb.values.astype(float)
fincop_rates = {"exec-only (3.0%)": (test.exec_only_h == 0).values,
                "full 4D (10.3%)": (test.pass_4d_h == 0).values}
for label, e in fincop_rates.items():
    rows.append(summary(f"FinCop cascade {label}, no Tier 1", test, e, ref))
    p = e.mean()
    # random: expected value, closed form
    acc_r = (1 - p) * test.acc_h_sbx.mean() + p * test.acc_s_hyb.mean()
    rows.append({"router": f"Random at {p*100:.1f}% (expected)", "escalation_pct": p * 100,
                 "accuracy_pct": acc_r * 100, "correct": acc_r * len(test),
                 "cost_per_1k_logged": (test.cost_h_sbx.mean() + p * test.cost_s_hyb.mean()) * 1000,
                 "diff_vs_frontier_pp": (acc_r - ref.mean()) * 100, "mcnemar_vs_frontier": np.nan})
wrong = (test.acc_h_sbx == 0).values
rows.append(summary(f"Oracle (escalate every Haiku error, {wrong.mean()*100:.1f}%)", test, wrong, ref))
helpful = wrong & (test.acc_s_hyb == 1).values
rows.append(summary(f"Oracle (escalate only where Sonnet fixes it, {helpful.mean()*100:.1f}%)", test, helpful, ref))


ROUTELLM_BERT_CHECKPOINT = "routellm/bert_gpt4_augmented"  # RouteLLM's default (routellm/controller.py)


def routellm_scores(questions):
    import os
    os.environ.setdefault("OPENAI_API_KEY", "placeholder-not-used-by-bert-router")
    try:
        from routellm.routers.routers import ROUTER_CLS
    except Exception as exc:  # show the real cause, not just "install it"
        sys.exit(f"Could not import RouteLLM ({type(exc).__name__}: {exc}). "
                 "Install with `pip install routellm` (without the [serve,eval] extras).")
    router = ROUTER_CLS["bert"](checkpoint_path=ROUTELLM_BERT_CHECKPOINT)
    return np.array([float(router.calculate_strong_win_rate(q)) for q in questions])


if args.routellm:
    s_dev, s_test = routellm_scores(dev.question), routellm_scores(test.question)
    for label, e in fincop_rates.items():
        # Equal-spend comparison: the threshold is the dev-score quantile that escalates FinCop's
        # test escalation rate (an operating point, not test labels); then applied unchanged to test.
        _, (thr, tf) = escalate_top(s_dev, rate=e.mean())
        e_r, _ = escalate_top(s_test, threshold=thr, tie_frac=tf)
        rows.append(summary(f"RouteLLM-BERT, threshold set on dev for {label}", test, e_r, ref))
    pd.DataFrame({"qid": test.qid, "routellm_bert": s_test}).to_csv(OUT / "router_scores_routellm.csv", index=False, lineterminator="\n")

if args.selfconf:
    sys.path.insert(0, str(Path(__file__).parent))
    import re
    cache = OUT / "router_scores_selfconf.csv"
    if cache.exists() and {"split", "raw"} <= set(pd.read_csv(cache, nrows=1).columns):
        sc = pd.read_csv(cache, keep_default_na=False)
        print(f"Using cached self-confidence scores from {cache.name} (delete it to re-query the API)")
    else:
        from common import CONFIDENCE_PROMPT, call, client, models  # noqa: E402
        from contexts import finqa_contexts  # noqa: E402  (needs Hugging Face access)
        slm, _ = models()
        cl = client()
        ctx_dev, ctx_test = finqa_contexts(dev, test)
        recs = []
        for split, df, ctxs in (("dev", dev, ctx_dev), ("test", test, ctx_test)):
            for r, ctx in zip(df.itertuples(), ctxs):
                if not isinstance(r.code_h, str) or r.exec_only_h == 0:
                    recs.append({"split": split, "qid": r.qid, "raw": "CRASHED", "scorer_cost": 0.0})
                    continue
                # 512, not 16: with a tiny budget the model can stop (stop_reason=max_tokens) before any text
                res = call(cl, slm, CONFIDENCE_PROMPT.format(context=ctx, question=r.question, program=r.code_h,
                                                             answer=r.pred_h_sbx), 512)
                recs.append({"split": split, "qid": r.qid, "raw": res["text"].strip(), "scorer_cost": res["cost"],
                             "stop_reason": res["stop_reason"], "tokens_out": res["tokens_out"], "blocks": res["blocks"]})
                answered = [x for x in recs if x["raw"] != "CRASHED"]
                if len(answered) == 3 and all(not x["raw"] for x in answered):
                    sys.exit(f"First replies are empty (stop_reason={res['stop_reason']}, blocks={res['blocks']}); "
                             "stopping before spending more. Paste this line to get it fixed.")
        sc = pd.DataFrame(recs)
        sc.to_csv(cache, index=False, lineterminator="\n")

    def parse(raw):
        """Confidence in [0, 1]; crashed programs and unparseable replies get NaN (handled below)."""
        if raw == "CRASHED":
            return -1.0  # crashed programs are escalated first, as in FinCop
        m = re.search(r"(?<![\d.])(?:0?\.\d+|1(?:\.0+)?|0)(?![\d.])", str(raw))
        return float(m.group()) if m else np.nan

    sc["conf"] = sc.raw.map(parse)
    bad = sc.conf.isna()
    print(f"Self-confidence replies: {len(sc)}; unparseable {int(bad.sum())}; distinct values "
          f"{sc.conf[~bad & (sc.conf >= 0)].nunique()}")
    print(sc.conf[~bad].value_counts().sort_index().to_string())
    scored = sc.raw != "CRASHED"
    if bad.sum() > 0.05 * scored.sum():
        if "stop_reason" in sc.columns:
            print(sc.loc[bad, "stop_reason"].value_counts().to_string())
        sys.exit(f"{int(bad.sum())} of {int(scored.sum())} replies have no readable confidence, so no self-confidence "
                 f"rows are reported. Delete {cache.name} and rerun after fixing the cause.")
    sc.loc[bad, "conf"] = 0.5  # neutral; at most 5% of replies, reported above
    c_dev = sc[sc.split == "dev"].set_index("qid").loc[dev.qid, "conf"].values
    test_sc = sc[sc.split == "test"].set_index("qid").loc[test.qid]
    c_test, cc_test = test_sc.conf.values, test_sc.scorer_cost.values
    for label, e in fincop_rates.items():
        _, (thr, tf) = escalate_top(-c_dev, rate=e.mean())   # low confidence = escalate
        e_s, _ = escalate_top(-c_test, threshold=thr, tie_frac=tf)
        r = summary(f"Self-confidence (FrugalGPT-style), threshold set on dev for {label}", test, e_s, ref)
        r["cost_per_1k_logged"] += cc_test.mean() * 1000  # scorer calls are not free
        rows.append(r)

t = pd.DataFrame(rows)
# Merge with earlier runs: keep rows for routers not recomputed this time (e.g. RouteLLM rows survive a
# --selfconf-only run), replace rows for routers that were.
prev_path = OUT / "router_baselines.csv"
if prev_path.exists():
    prev = pd.read_csv(prev_path)
    prev = prev[~prev.router.isin(t.router)]
    prev = prev[prev.router.str.startswith(("RouteLLM", "Self-confidence"))]  # always recompute the rest
    t = pd.concat([t, prev], ignore_index=True)
t.to_csv(prev_path, index=False, lineterminator="\n")
pd.set_option("display.width", 200)
print(t.round(3).to_string(index=False))
