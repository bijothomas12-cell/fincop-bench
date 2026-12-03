"""V_evid threshold ablation on the logged FinQA programs (needs Hugging Face access, no API key).

Grid: grounding share threshold x numeric tolerance x exempt-constant set.
For each setting, recompute V_evid on every runnable Haiku program, then report
static-flag precision/recall and the FinCop (6b-style) accuracy and escalation
when V_evid is combined with the logged V_unit and V_sem.

    pip install datasets
    python -I revision/experiments/v_evid_ablation.py [REPO_ROOT]
"""
import ast
import json
import re
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from contexts import finqa_contexts  # noqa: E402

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
OUT = ROOT / "revision" / "out"
OUT.mkdir(parents=True, exist_ok=True)

EXEMPT = {"paper": {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 12.0, 100.0},
          "minimal": {0.0, 1.0, 100.0},
          "none": set()}
THRESHOLDS = (0.5, 0.6, 0.75, 0.9, 1.0)
TOLERANCES = (0.001, 0.005, 0.01)


def ctx_numbers(ctx):
    vals = set()
    for tok in re.findall(r"-?\d[\d,]*\.?\d*", ctx):
        try:
            v = abs(float(tok.replace(",", "")))
        except ValueError:
            continue
        vals.update((v, v * 1000.0, v / 1000.0))
    return np.array(sorted(vals))


def literals(code):
    return [abs(float(n.value)) for n in ast.walk(ast.parse(code))
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)]


def v_evid(code, nums, thr, tol, exempt):
    lits = [x for x in literals(code) if x not in exempt and not (1990 <= x <= 2030)]
    if not lits:
        return True
    g = sum(1 for x in lits if np.any(np.abs(x - nums) <= np.maximum(1e-3, tol * nums)))
    return g / len(lits) >= thr


def main():
    test = pd.read_csv(ROOT / "fincop_v2_finqa_test300.csv", float_precision="round_trip")
    dev = pd.read_csv(ROOT / "fincop_v2_dev.csv", float_precision="round_trip")
    _, ctx = finqa_contexts(dev, test)
    flags = test.flags_h.apply(json.loads)
    ok = (test.acc_h_sbx == 1).values
    ex = (test.exec_only_h == 1).values
    other = np.array([f.get("V_unit", True) and f.get("V_sem", True) for f in flags])
    nums = [ctx_numbers(c) for c in ctx]
    is_bool = test.question.str.strip().str.lower().str.match(r"^(did|was|were|is|are|does|do|has|have) ").values

    # sanity: paper setting must reproduce the logged V_evid
    logged = np.array([f.get("V_evid", False) for f in flags])
    paper = np.array([ex[i] and v_evid(test.code_h[i], nums[i], 0.75, 0.005, EXEMPT["paper"]) for i in range(len(test))])
    n_rep, n_ex = int((paper == logged)[ex].sum()), int(ex.sum())
    print(f"reproduces logged V_evid on {n_rep}/{n_ex} runnable programs")
    (OUT / "a4b_v_evid_reproduction.txt").write_text(f"{n_rep} {n_ex}\n", newline="\n")

    rows = []
    for thr, tol, ex_name in product(THRESHOLDS, TOLERANCES, EXEMPT):
        ve = np.array([ex[i] and v_evid(test.code_h[i], nums[i], thr, tol, EXEMPT[ex_name]) for i in range(len(test))])
        gate = ex & ve & other
        static = ex & ~gate
        tp = int((static & ~ok).sum())
        e = ~gate & ~is_bool
        acc = np.where(is_bool, test.acc_h_dir, np.where(e, test.acc_s_hyb, test.acc_h_sbx))
        rows.append({"threshold": thr, "tolerance": tol, "exempt_set": ex_name,
                     "v_evid_flags": int((ex & ~ve).sum()), "static_flags": int(static.sum()),
                     "static_precision": tp / static.sum() * 100 if static.sum() else np.nan,
                     "static_recall": tp / max(int((ex & ~ok).sum()), 1) * 100,
                     "escalation_pct": e.mean() * 100, "accuracy_pct": acc.mean() * 100})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "a4b_v_evid_ablation.csv", index=False, lineterminator="\n")
    show = t.copy()
    show["tolerance"] = (show.tolerance * 100).map("{:.1f}%".format)
    print(show.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
