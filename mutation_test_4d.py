"""Mutation testing for FinCop's 4D-Validate checks (hypothesis H3).

Takes the SLM programs that were CORRECT in the logged FinQA run, injects
known financial error types, and measures which 4D-Validate checks detect each
error type. No API calls are made, so the run costs nothing.

The 4D-Validate functions are loaded directly from your benchmark source
(fincop_v2_benchmark.py) without running its top-level code, so the rules
tested here are exactly the rules used in the paper.

Usage (from the fincop-bench repository root):
    pip install datasets pandas numpy
    python mutation_test_4d.py --repo . --contexts flare
    python mutation_test_4d.py --repo . --selftest    # offline smoke test

Outputs:
    mutation_results.csv      one row per mutant
    mutation_summary.csv      detection recall per operator x check (Wilson 95% CI)
    mutation_table.tex        LaTeX rows for the paper
"""
import argparse
import ast
import json
import math
import re
import sys

import numpy as np
import pandas as pd

TRIVIAL = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 12.0, 100.0}
CHECKS = ["V_exec", "V_evid", "V_unit", "V_sem"]


# ---------------------------------------------------------------------------
# Load the exact 4D-Validate rules from the benchmark without side effects
# ---------------------------------------------------------------------------
def load_rules(benchmark_path):
    src = open(benchmark_path, encoding="utf-8").read()
    tree = ast.parse(src)
    wanted = {"run_4d_verification", "extract_ast_features",
              "extract_context_numbers", "standard_finqa_accuracy"}
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    missing = wanted - {d.name for d in defs}
    if missing:
        sys.exit(f"Could not find {missing} in {benchmark_path}")
    module = ast.Module(body=defs, type_ignores=[])
    ns = {"ast": ast, "re": re, "sys": sys, "json": json, "math": math,
          "subprocess": __import__("subprocess")}
    exec(compile(module, benchmark_path, "exec"), ns)
    return ns["run_4d_verification"], ns["standard_finqa_accuracy"]


# ---------------------------------------------------------------------------
# Mutation operators: each returns mutated code or None if not applicable
# ---------------------------------------------------------------------------
def _literals(tree):
    return [n for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float))
            and not isinstance(n.value, bool)
            and abs(float(n.value)) not in TRIVIAL
            and not (1990 <= abs(float(n.value)) <= 2030)]


class _ReplaceFirst(ast.NodeTransformer):
    def __init__(self, match, build):
        self.match, self.build, self.done = match, build, False

    def generic_visit(self, node):
        if not self.done and self.match(node):
            self.done = True
            return self.build(node)
        return super().generic_visit(node)


def _transform(code, match, build):
    tree = ast.parse(code)
    t = _ReplaceFirst(match, build)
    new = ast.fix_missing_locations(t.visit(tree))
    return ast.unparse(new) if t.done else None


def m_scale_up(code, q, ctx_nums):
    return code + "\nresult = result * 1000"


def m_scale_down(code, q, ctx_nums):
    return code + "\nresult = result / 1000"


def m_pct_unnormalised(code, q, ctx_nums):
    if not re.search(r"(percent|percentage|%)", q.lower()):
        return None
    return code + "\nresult = result * 100"


def m_drop_division(code, q, ctx_nums):
    return _transform(code, lambda n: isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div),
                      lambda n: n.left)


def m_swap_operands(code, q, ctx_nums):
    return _transform(code,
                      lambda n: isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Sub, ast.Div)),
                      lambda n: ast.BinOp(left=n.right, op=n.op, right=n.left))


def m_ungrounded_literal(code, q, ctx_nums):
    lits = _literals(ast.parse(code))
    if not lits:
        return None
    target = lits[0].value
    return _transform(code,
                      lambda n: isinstance(n, ast.Constant) and n.value == target,
                      lambda n: ast.Constant(round(float(n.value) * 1.37, 4)))


def m_wrong_row_literal(code, q, ctx_nums):
    """Negative control: swap a literal for a DIFFERENT number from the context
    of similar magnitude (simulates picking the wrong row/year). 4D-Validate is
    not designed to catch this, so detection should be near the FP rate."""
    lits = _literals(ast.parse(code))
    if not lits:
        return None
    x = abs(float(lits[0].value))
    cands = sorted(c for c in ctx_nums
                   if c not in TRIVIAL and abs(c - x) > max(1e-3, 0.005 * x)
                   and 0.5 <= (c / x if x else 0) <= 2.0)
    if not cands:
        return None
    repl = min(cands, key=lambda c: abs(c - x))
    target = lits[0].value
    return _transform(code,
                      lambda n: isinstance(n, ast.Constant) and n.value == target,
                      lambda n: ast.Constant(repl))


OPERATORS = {
    "scale_up_x1000": m_scale_up,
    "scale_down_div1000": m_scale_down,
    "pct_unnormalised_x100": m_pct_unnormalised,
    "drop_division": m_drop_division,
    "swap_operands": m_swap_operands,
    "ungrounded_literal": m_ungrounded_literal,
    "wrong_row_literal (control)": m_wrong_row_literal,
}


def context_numbers(ctx):
    vals = set()
    for tok in re.findall(r"-?\d[\d,]*\.?\d*", ctx):
        try:
            vals.add(abs(float(tok.replace(",", ""))))
        except ValueError:
            pass
    return vals


# ---------------------------------------------------------------------------
# Contexts
# ---------------------------------------------------------------------------
def flare_contexts(df):
    """Rebuild the exact retrieved context (top-5 pooled docs) used in the run.

    Mirrors load_flare_split(): one RNG (seed 42) draws the dev sample first,
    then the test sample; the pooled corpus is the test sample in draw order.
    """
    from datasets import load_dataset
    rng = np.random.default_rng(42)
    valid = load_dataset("ChanceFocus/flare-finqa", split="valid")
    test = load_dataset("ChanceFocus/flare-finqa", split="test")
    rng.choice(len(valid), size=min(100, len(valid)), replace=False)
    idx = rng.choice(len(test), size=min(300, len(test)), replace=False)
    corpus, qids = [], []
    for new_i, orig_i in enumerate(idx):
        row = test[int(orig_i)]
        raw = str(row.get("query", ""))
        corpus.append(re.sub(r"^Please answer the given financial question.*?\n", "", raw).strip())
        qids.append(f"finqa_test_{row.get('id', new_i)}")
    if qids != list(df.qid):
        sys.exit("Rebuilt sample order does not match the CSV qids; "
                 "check the dataset version or sampling code.")
    return [("\n---\n".join(corpus[j] for j in json.loads(t))) for t in df.top_doc_ids]


SELFTEST = [
    ("Table (in thousands): Cash = $45,200; Short-term debt = $12,800. Report net cash in millions.",
     "What is net cash in millions?", "32.4", "result = (45200 - 12800) / 1000"),
    ("Consolidated Statement (in thousands): Net loss was $(84,500) in 2024 vs. $(112,000) in 2023.",
     "What was the percentage reduction in net loss from 2023 to 2024?", "0.2455",
     "result = (112000 - 84500) / 112000"),
    ("Note 4: Total Debt = $4.8 billion; Shareholders' Equity = $3,200 million.",
     "What is the debt-to-equity ratio?", "1.5", "result = 4800 / 3200"),
    ("2023 Restated Revenue: $910.0 million (originally reported as $895.0 million). 2024 Revenue: $982.8 million.",
     "What was the YoY revenue growth rate using restated 2023 figures?", "0.08",
     "result = (982.8 - 910.0) / 910.0"),
]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h) * 100, min(1.0, c + h) * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--contexts", choices=["flare"], default="flare")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    run_4d, score = load_rules(f"{args.repo}/fincop_v2_benchmark.py")

    if args.selftest:
        items = [{"qid": f"selftest_{i}", "question": q, "gold": g, "code": c, "ctx": ctx}
                 for i, (ctx, q, g, c) in enumerate(SELFTEST)]
    else:
        df = pd.read_csv(f"{args.repo}/fincop_v2_finqa_test300.csv", float_precision="round_trip")
        ctxs = flare_contexts(df)
        keep = (df.acc_h_sbx == 1) & (df.exec_only_h == 1)
        items = [{"qid": r.qid, "question": r.question, "gold": str(r.gold),
                  "code": r.code_h, "ctx": ctxs[i]}
                 for i, r in enumerate(df.itertuples()) if keep.iloc[i]]
        print(f"{len(items)} correct, runnable SLM programs to mutate")

    rows = []
    for it in items:
        ctx_nums = context_numbers(it["ctx"])
        # Unmutated baseline: false-positive rate of each check on correct code
        _, flags, _ = run_4d(it["code"], it["ctx"], it["question"])
        rows.append({"qid": it["qid"], "operator": "none (correct program)",
                     "effective": False, **{k: not flags[k] for k in CHECKS}})
        for name, op in OPERATORS.items():
            try:
                mutant = op(it["code"], it["question"], ctx_nums)
            except Exception:
                mutant = None
            if not mutant or mutant == it["code"]:
                continue
            val, flags, _ = run_4d(mutant, it["ctx"], it["question"])
            wrong = val is None or not score(val, it["gold"], it["question"])
            rows.append({"qid": it["qid"], "operator": name, "effective": bool(wrong),
                         "mutant": mutant, **{k: not flags[k] for k in CHECKS}})

    res = pd.DataFrame(rows)
    res["any_static"] = res.V_evid | res.V_unit | res.V_sem
    res["any_4d"] = res.any_static | res.V_exec
    res.to_csv("mutation_results.csv", index=False)

    summary = []
    for name in ["none (correct program)"] + list(OPERATORS):
        sub = res[res.operator == name]
        if name != "none (correct program)":
            sub = sub[sub.effective]          # only mutants that change the answer
        n = len(sub)
        rec = {"operator": name, "n": n}
        for k in CHECKS + ["any_static", "any_4d"]:
            hit = int(sub[k].sum()) if n else 0
            lo, hi = wilson(hit, n)
            rec[k] = f"{hit}/{n} ({(hit / n * 100 if n else float('nan')):.1f}%, [{lo:.1f}, {hi:.1f}])"
        summary.append(rec)
    summ = pd.DataFrame(summary)
    summ.to_csv("mutation_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ.to_string(index=False))

    with open("mutation_table.tex", "w") as fh:
        for rec in summary:
            def pct(cell):
                return cell.split("(")[1].split(",")[0].replace("%", r"\%")
            fh.write(f"{rec['operator'].replace('_', chr(92) + '_')} & {rec['n']} & "
                     + " & ".join(pct(rec[k]) for k in ["V_evid", "V_unit", "V_sem", "any_static"])
                     + r" \\" + "\n")
    print("\nWrote mutation_results.csv, mutation_summary.csv, mutation_table.tex")
    print("Row 'none' = false-positive rate on correct programs; other rows = detection recall.")


if __name__ == "__main__":
    main()