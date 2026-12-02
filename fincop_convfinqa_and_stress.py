import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import ast
import re
import sys
import time
import json
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import chi2
from dotenv import load_dotenv
from anthropic import Anthropic
from datasets import load_dataset
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

load_dotenv(override=True)
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

SLM_MODEL = "claude-haiku-5-5"
FRONTIER_MODEL = "claude-sonnet-5-5"
TOP_K = 5
GAMMA = 10.0

rng = np.random.default_rng(42)
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")


def ratio_entropy(top_scores, gamma=GAMMA):
    s_max = float(np.max(top_scores))
    if s_max <= 1e-12:
        return 1.0
    ratios = np.clip(top_scores / s_max, 0.0, 1.0)
    logits = gamma * (ratios - 1.0)
    probs = np.exp(logits)
    probs /= np.sum(probs)
    ent = -np.sum(probs * np.log(probs + 1e-12))
    return float(ent / np.log(len(top_scores)))


def retrieve(query, corpus, bm25, embs, mode="bm25", top_k=TOP_K):
    b_raw = bm25.get_scores(query.lower().split())
    if mode == "bm25":
        scores = b_raw
    else:
        q_emb = embedder.encode([query], normalize_embeddings=True)
        d_raw = np.dot(embs, q_emb.T).flatten()
        b_norm = b_raw / (np.max(b_raw) + 1e-9)
        d_norm = np.clip(d_raw, 0.0, 1.0)
        scores = 0.5 * b_norm + 0.5 * d_norm
    idx = np.argsort(scores)[::-1][:top_k]
    docs = [corpus[i] for i in idx]
    return "\n---\n".join(docs), idx, scores[idx], ratio_entropy(scores[idx])


def first_text(resp):
    for block in resp.content:
        if getattr(block, "type", None) == "text":
            return block.text
    return ""


def standard_finqa_accuracy(pred, gold, question):
    if pred is None:
        return 0
    pred_s = str(pred).strip().lower()
    gold_s = str(gold).strip().lower()
    if gold_s in ("yes", "no"):
        return int(pred_s.startswith(gold_s))
    try:
        g_val = float(re.sub(r"[^\d.\-]", "", gold_s))
        nums = re.findall(r"-?\d+\.?\d*", pred_s.replace(",", ""))
        if not nums:
            return 0
        p_val = float(nums[-1])
        if abs(p_val - g_val) <= max(1e-3, 0.005 * abs(g_val)):
            return 1
        asks_pct = bool(re.search(r"(percent|percentage|%)", question.lower()))
        if asks_pct and abs((p_val / 100.0) - g_val) <= max(1e-3, 0.005 * abs(g_val)):
            return 1
        return 0
    except Exception:
        return int(gold_s in pred_s)
def extract_context_numbers(context):
    raw_nums = re.findall(r"-?\d[\d,]*\.?\d*", context)
    vals = set()
    for token in raw_nums:
        try:
            v = abs(float(token.replace(",", "")))
            vals.add(v)
            vals.add(v * 1000.0)
            vals.add(v / 1000.0)
        except ValueError:
            pass
    return vals


def extract_ast_features(code_str):
    tree = ast.parse(code_str)
    literals = []
    has_div = False
    has_sub = False
    has_scale_mult = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            literals.append(abs(float(node.value)))
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Div):
                has_div = True
            elif isinstance(node.op, ast.Sub):
                has_sub = True
            elif isinstance(node.op, ast.Mult):
                for side in (node.left, node.right):
                    if isinstance(side, ast.Constant) and side.value in (1000, 1000000, 1e3, 1e6):
                        has_scale_mult = True
    return literals, has_div, has_sub, has_scale_mult


def run_4d_verification(code_str, context, question, timeout_s=2.0):
    flags = {"V_exec": False, "V_evid": False, "V_unit": False, "V_sem": False}
    runner = (
        "import json, math\n"
        "SAFE = {'abs': abs, 'round': round, 'min': min, 'max': max, "
        "'sum': sum, 'pow': pow, 'float': float, 'int': int, 'len': len}\n"
        "env = {'__builtins__': SAFE, 'math': math}\n"
        f"exec({json.dumps(code_str)}, env, env)\n"
        "res = env.get('result', None)\n"
        "ok = isinstance(res, (int, float)) and not isinstance(res, bool) and math.isfinite(float(res))\n"
        "print(json.dumps({'ok': ok, 'result': float(res) if ok else None}))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            capture_output=True, text=True, timeout=timeout_s
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None, flags
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        if not data.get("ok"):
            return None, flags
        result_val = float(data["result"])
        flags["V_exec"] = True
    except Exception:
        return None, flags

    try:
        literals, has_div, has_sub, has_scale_mult = extract_ast_features(code_str)
    except Exception:
        return result_val, flags

    ctx_nums = extract_context_numbers(context)
    trivial = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 12.0, 100.0}
    non_trivial = [x for x in literals if x not in trivial and not (1990 <= x <= 2030)]
    if not non_trivial:
        flags["V_evid"] = True
    else:
        grounded = sum(
            1 for x in non_trivial
            if any(abs(x - c) <= max(1e-3, 0.005 * c) for c in ctx_nums)
        )
        flags["V_evid"] = (grounded / len(non_trivial)) >= 0.75

    q_low = question.lower()
    asks_pct = bool(re.search(r"(percent|percentage|%)", q_low))
    if asks_pct and abs(result_val) > 5.0:
        flags["V_unit"] = False
    elif has_scale_mult and not re.search(r"(thousand|million|billion)", q_low):
        flags["V_unit"] = False
    else:
        flags["V_unit"] = True

    needs_div = bool(re.search(r"\b(percent|percentage|ratio|average|mean|proportion|margin|return|rate)\b|%", q_low))
    needs_sub = bool(re.search(r"\b(change|difference|increase|decrease|growth)\b", q_low))
    sem_ok = True
    if needs_div and not has_div:
        sem_ok = False
    if needs_sub and not (has_sub or has_div):
        sem_ok = False
    flags["V_sem"] = sem_ok
    return result_val, flags


def call_direct(context, question, model, in_rate, out_rate):
    t0 = time.perf_counter()
    prompt = f"Context:\n{context}\n\nReturn ONLY the final answer (number or yes/no): {question}"
    resp = client.messages.create(
        model=model, max_tokens=150,
        messages=[{"role": "user", "content": prompt}],
    )
    lat = time.perf_counter() - t0
    cost = (resp.usage.input_tokens * in_rate + resp.usage.output_tokens * out_rate) / 1e6
    return first_text(resp).strip(), cost, lat


def call_4d_program(context, question, model, in_rate, out_rate):
    t0 = time.perf_counter()
    prompt = (
        "Write a concise Python snippet assigning the final numerical answer to `result` using ONLY numbers from the context.\n"
        "If the question asks for a percentage, express `result` as a decimal (e.g., 14.5% -> 0.145).\n"
        "Output ONLY valid Python inside ```python ... ```.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    resp = client.messages.create(
        model=model, max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )
    lat = time.perf_counter() - t0
    cost = (resp.usage.input_tokens * in_rate + resp.usage.output_tokens * out_rate) / 1e6
    m = re.search(r"```python\s*(.*?)\s*```", first_text(resp), re.DOTALL)
    if not m:
        return None, "", {"V_exec": False, "V_evid": False, "V_unit": False, "V_sem": False}, cost, lat
    code = m.group(1).strip()
    val, flags = run_4d_verification(code, context, question)
    return val, code, flags, cost, lat
def bootstrap_ci(arr, n_boot=5000):
    b_means = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    return round(float(np.percentile(b_means, 2.5)) * 100, 1), round(float(np.percentile(b_means, 97.5)) * 100, 1)


def mcnemar_pvalue(a, b):
    b01 = int(np.sum((a == 1) & (b == 0)))
    b10 = int(np.sum((a == 0) & (b == 1)))
    if b01 + b10 == 0:
        return 1.0
    stat = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
    return float(1.0 - chi2.cdf(stat, df=1))


def load_convfinqa_fixed(n_samples=150):
    ds = load_dataset("ChanceFocus/flare-convfinqa", split="test")
    idx = rng.choice(len(ds), size=min(n_samples, len(ds)), replace=False)
    corpus, items = [], []
    for new_i, orig_i in enumerate(idx):
        row = ds[int(orig_i)]
        raw = str(row["query"]).strip()
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        q_line = lines[-1]
        for ln in reversed(lines):
            if "?" in ln:
                q_line = re.sub(r"^(Question|User|Q)\s*:\s*", "", ln, flags=re.I).strip()
                break
        corpus.append(raw)
        items.append({
            "qid": f"convfinqa_{row['id']}",
            "question": q_line,
            "gold": str(row["answer"]).strip(),
            "gold_doc_idx": new_i,
        })
    bm25 = BM25Okapi([d.lower().split() for d in corpus])
    embs = embedder.encode(corpus, normalize_embeddings=True, show_progress_bar=False)
    return corpus, items, bm25, embs


def run_convfinqa(n_samples=150):
    print(f"Loading ConvFinQA test split (n={n_samples}, seed=42)...")
    corpus, queries, bm25, embs = load_convfinqa_fixed(n_samples)
    rows = []
    for i, q in enumerate(queries):
        if (i + 1) % 25 == 0:
            print(f"  [CONVFINQA] {i + 1}/{len(queries)}...")
        b_ctx, b_idx, _, ent = retrieve(q["question"], corpus, bm25, embs, mode="bm25")
        h_ctx, h_idx, _, _ = retrieve(q["question"], corpus, bm25, embs, mode="hybrid")

        p_h_dir, c_h_dir, l_h_dir = call_direct(b_ctx, q["question"], SLM_MODEL, 0.10, 0.50)
        v_h, _, flg_h, c_h_sbx, l_h_sbx = call_4d_program(b_ctx, q["question"], SLM_MODEL, 0.10, 0.50)
        v_sh, _, _, c_s_hyb, l_s_hyb = call_4d_program(h_ctx, q["question"], FRONTIER_MODEL, 2.00, 10.00)

        rows.append({
            "qid": q["qid"],
            "ent": ent,
            "recall_bm25": int(q["gold_doc_idx"] in b_idx),
            "recall_hyb": int(q["gold_doc_idx"] in h_idx),
            "acc_h_dir": standard_finqa_accuracy(p_h_dir, q["gold"], q["question"]),
            "cost_h_dir": c_h_dir,
            "lat_h_dir": l_h_dir,
            "acc_h_sbx": standard_finqa_accuracy(v_h, q["gold"], q["question"]),
            "cost_h_sbx": c_h_sbx,
            "lat_h_sbx": l_h_sbx,
            "exec_only_h": int(flg_h["V_exec"]),
            "pass_4d_h": int(all(flg_h.values())),
            "acc_s_hyb": standard_finqa_accuracy(v_sh, q["gold"], q["question"]),
            "cost_s_hyb": c_s_hyb,
            "lat_s_hyb": l_s_hyb,
        })
    df = pd.DataFrame(rows)
    df.to_csv("fincop_v2_convfinqa_fixed150.csv", index=False)

    print(f"\n[ConvFinQA_n150] BM25 R@5={df['recall_bm25'].mean()*100:.1f}% | Hybrid R@5={df['recall_hyb'].mean()*100:.1f}%")
    fc_acc = np.where(df["pass_4d_h"] == 1, df["acc_h_sbx"], df["acc_s_hyb"])
    fc_cost = np.where(df["pass_4d_h"] == 1, df["cost_h_sbx"], df["cost_h_sbx"] + df["cost_s_hyb"])
    fc_lat = np.where(df["pass_4d_h"] == 1, df["lat_h_sbx"], df["lat_h_sbx"] + df["lat_s_hyb"])
    fc_esc = 1 - df["pass_4d_h"].values

    ex_acc = np.where(df["exec_only_h"] == 1, df["acc_h_sbx"], df["acc_s_hyb"])
    ex_cost = np.where(df["exec_only_h"] == 1, df["cost_h_sbx"], df["cost_h_sbx"] + df["cost_s_hyb"])
    ex_lat = np.where(df["exec_only_h"] == 1, df["lat_h_sbx"], df["lat_h_sbx"] + df["lat_s_hyb"])
    ex_esc = 1 - df["exec_only_h"].values

    summary = []
    for name, acc, cost, lat, esc in [
        ("1. Single-Tier Haiku Direct (BM25)", df["acc_h_dir"].values, df["cost_h_dir"].values, df["lat_h_dir"].values, np.zeros(len(df))),
        ("2. Single-Tier Haiku + 4D-Python (No Fallback)", df["acc_h_sbx"].values, df["cost_h_sbx"].values, df["lat_h_sbx"].values, np.zeros(len(df))),
        ("3. Always-Frontier Sonnet + 4D-Python (Hybrid)", df["acc_s_hyb"].values, df["cost_s_hyb"].values, df["lat_s_hyb"].values, np.ones(len(df))),
        ("4a. FinCop (Exec-Only Gate)", ex_acc, ex_cost, ex_lat, ex_esc),
        ("4b. FinCop (Full 4D-Verify)", fc_acc, fc_cost, fc_lat, fc_esc),
    ]:
        lo, hi = bootstrap_ci(acc)
        p_val = mcnemar_pvalue(acc, df["acc_s_hyb"].values)
        summary.append({
            "Architecture": name,
            "Acc_Pct": round(float(np.mean(acc)) * 100, 1),
            "CI_95": f"[{lo}, {hi}]",
            "McNemar_p": round(p_val, 3),
            "Cost_1k_USD": round(float(np.mean(cost)) * 1000, 2),
            "Lat_s": round(float(np.mean(lat)), 2),
            "Esc_Pct": round(float(np.mean(esc)) * 100, 1),
        })
    print("\n=== CONVFINQA TEST RESULTS (n=150, seed=42) ===")
    print(pd.DataFrame(summary).to_string(index=False))


def run_adversarial_unit_stress():
    print("\nRunning Adversarial Financial Unit & Scale Stress Suite (n=50)...")
    cases = [
        ("Table (in thousands): Cash = $45,200; Short-term debt = $12,800. Report net cash in millions.", "What is net cash in millions?", "32.4"),
        ("Table ($ in millions): Operating Revenue = $1,420.5; Total Revenue = $1,680.0; Operating Expenses = $1,110.2.", "What was the percentage increase in operating margin if prior year operating margin was 18.0%?", "0.213"),
        ("Consolidated Statement (in thousands): Net loss was $(84,500) in 2024 vs. $(112,000) in 2023.", "What was the percentage reduction in net loss from 2023 to 2024?", "0.2455"),
        ("Note 4: Total Debt = $4.8 billion; Shareholders' Equity = $3,200 million.", "What is the debt-to-equity ratio?", "1.5"),
        ("2023 Restated Revenue: $910.0 million (originally reported as $895.0 million). 2024 Revenue: $982.8 million.", "What was the YoY revenue growth rate using restated 2023 figures?", "0.08"),
    ] * 10
    rows = []
    for idx, (ctx, q, gold) in enumerate(cases):
        v_h, _, flg_h, c_h, _ = call_4d_program(ctx, q, SLM_MODEL, 0.10, 0.50)
        v_s, _, _, c_s, _ = call_4d_program(ctx, q, FRONTIER_MODEL, 2.00, 10.00)
        rows.append({
            "case": idx % 5,
            "acc_h": standard_finqa_accuracy(v_h, gold, q),
            "exec_h": int(flg_h["V_exec"]),
            "pass_4d_h": int(all(flg_h.values())),
            "acc_s": standard_finqa_accuracy(v_s, gold, q),
            "cost_h": c_h,
            "cost_s": c_s,
        })
    df = pd.DataFrame(rows)
    df.to_csv("fincop_adversarial_stress50.csv", index=False)
    print("\n=== ADVERSARIAL UNIT/SCALE/RESTATEMENT STRESS RESULTS (n=50) ===")
    print(f"  Haiku + Exec-Only Sandbox Acc : {df['acc_h'].mean()*100:.1f}%")
    ex_esc_acc = np.where(df["exec_h"] == 1, df["acc_h"], df["acc_s"])
    fd_esc_acc = np.where(df["pass_4d_h"] == 1, df["acc_h"], df["acc_s"])
    print(f"  FinCop (Exec-Only Gate) Acc   : {np.mean(ex_esc_acc)*100:.1f}% (Esc={100 - df['exec_h'].mean()*100:.1f}%)")
    print(f"  FinCop (4D-Verify Gate) Acc   : {np.mean(fd_esc_acc)*100:.1f}% (Esc={100 - df['pass_4d_h'].mean()*100:.1f}%)")
    print(f"  Always-Frontier Sonnet Acc    : {df['acc_s'].mean()*100:.1f}%")


if __name__ == "__main__":
    run_convfinqa(150)
    run_adversarial_unit_stress()
