"""Shared routing helpers for router_baselines.py and analyses.py (one implementation, no drift)."""
import re

import numpy as np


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


def parse_confidence(raw):
    """Self-reported confidence in [0, 1]. Crashed programs -> -1 (escalated first, as in FinCop);
    replies without a readable number -> NaN."""
    if raw == "CRASHED":
        return -1.0
    m = re.search(r"(?<![\d.])(?:0?\.\d+|1(?:\.0+)?|0)(?![\d.])", str(raw))
    return float(m.group()) if m else np.nan


def selfconf_scores(sc, dev_qids, test_qids):
    """Dev/test confidence arrays from the cached replies; unreadable replies -> 0.5 (neutral)."""
    sc = sc.copy()
    sc["conf"] = sc.raw.map(parse_confidence)
    bad = sc.conf.isna()
    sc.loc[bad, "conf"] = 0.5
    c_dev = sc[sc.split == "dev"].set_index("qid").loc[list(dev_qids), "conf"].values
    test_sc = sc[sc.split == "test"].set_index("qid").loc[list(test_qids)]
    return c_dev, test_sc.conf.values, test_sc.scorer_cost.astype(float).values, int(bad.sum())
