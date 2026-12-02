import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import re
import sys
import time
import json
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score
from dotenv import load_dotenv
from anthropic import Anthropic
from datasets import load_dataset
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

load_dotenv(override=True)
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

SLM_MODEL = "claude-haiku-5-5"
FRONTIER_MODEL = "claude-sonnet-5-5"
SEED = 42
TOP_K = 5
GAMMA = 10.0

print("Loading FinQA dev & test splits (seed=42)...")
ds_dev = load_dataset("ChanceFocus/flare-finqa", split="valid")
ds_test = load_dataset("ChanceFocus/flare-finqa", split="test")

rng = np.random.default_rng(SEED)
dev_idx = rng.choice(len(ds_dev), size=min(100, len(ds_dev)), replace=False)
test_idx = rng.choice(len(ds_test), size=300, replace=False)


def build_split(ds, indices, prefix):
    corpus, items = [], []
    for new_i, orig_i in enumerate(indices):
        row = ds[int(orig_i)]
        ctx = row["query"].replace(
            "Please answer the given financial question based on the context.", ""
        ).strip()
        corpus.append(ctx)
        items.append({
            "qid": f"{prefix}_{row['id']}",
            "question": row["text"].strip(),
            "gold": str(row["answer"]).strip(),
            "gold_doc_idx": new_i,
        })
    return corpus, items


dev_corpus, dev_queries = build_split(ds_dev, dev_idx, "dev")
test_corpus, test_queries = build_split(ds_test, test_idx, "test")

embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")


def build_indexes(corpus):
    bm25 = BM25Okapi([d.lower().split() for d in corpus])
    embs = embedder.encode(corpus, normalize_embeddings=True, show_progress_bar=False)
    return bm25, embs


dev_bm25, dev_embs = build_indexes(dev_corpus)
test_bm25, test_embs = build_indexes(test_corpus)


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
        if mode == "dense":
            scores = d_raw
        else:
            b_norm = b_raw / (np.max(b_raw) + 1e-9)
            d_norm = np.clip(d_raw, 0.0, 1.0)
            scores = 0.5 * b_norm + 0.5 * d_norm
    idx = np.argsort(scores)[::-1][:top_k]
    context_str = "\n---\n".join([corpus[i] for i in idx])
    return context_str, idx, ratio_entropy(scores[idx])


MATH_PATTERN = re.compile(
    r"\b(percent|percentage|ratio|change|difference|total|average|mean|growth|increase|decrease|sum|proportion|margin|return|rate|how much|what was the)\b|%",
    re.IGNORECASE,
)


def math_intent(question):
    return int(bool(MATH_PATTERN.search(question)))


def first_text(resp):
    for block in resp.content:
        if getattr(block, "type", None) == "text":
            return block.text
    return ""


def standard_finqa_accuracy(pred, gold, question):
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


def execute_isolated_sandbox(code_str, timeout_s=2.0):
    runner = (
        "import json, math\n"
        "SAFE = {'abs': abs, 'round': round, 'min': min, 'max': max, "
        "'sum': sum, 'pow': pow, 'float': float, 'int': int, 'len': len}\n"
        "env = {'__builtins__': SAFE, 'math': math}\n"
        f"exec({json.dumps(code_str)}, env, env)\n"
        "res = env.get('result', None)\n"
        "ok = (res is not None) and (not isinstance(res, bool))\n"
        "out = float(res) if isinstance(res, (int, float)) else str(res)\n"
        "print(json.dumps({'ok': ok, 'result': out}))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            return None, False
        lines = proc.stdout.strip().splitlines()
        if not lines:
            return None, False
        data = json.loads(lines[-1])
        return data.get("result"), bool(data.get("ok"))
    except Exception:
        return None, False


def call_direct(context, question, model, in_rate, out_rate):
    t0 = time.perf_counter()
    prompt = f"Context:\n{context}\n\nReturn ONLY the final answer (number or yes/no): {question}"
    resp = client.messages.create(
        model=model,
        max_tokens=150,
        temperature=0.0,
        messages=[{"role": "user", "content": prompt}],
    )
    lat = time.perf_counter() - t0
    cost = (resp.usage.input_tokens * in_rate + resp.usage.output_tokens * out_rate) / 1e6
    return first_text(resp).strip(), cost, lat


def call_sandbox(context, question, model, in_rate, out_rate):
    t0 = time.perf_counter()
    prompt = (
        "Write a concise Python snippet assigning the final numerical answer to `result` using ONLY the context.\n"
        "If the question asks for a percentage, express `result` as a decimal (e.g., 14.5% -> 0.145).\n"
        "Output ONLY valid Python inside ```python ... ```.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    resp = client.messages.create(
        model=model,
        max_tokens=512,
        temperature=0.0,
        messages=[{"role": "user", "content": prompt}],
    )
    lat = time.perf_counter() - t0
    cost = (resp.usage.input_tokens * in_rate + resp.usage.output_tokens * out_rate) / 1e6
    m = re.search(r"```python\s*(.*?)\s*```", first_text(resp), re.DOTALL)
    if not m:
        return None, cost, lat, False
    res, ok = execute_isolated_sandbox(m.group(1))
    return res, cost, lat, ok


def collect_predictions(queries, corpus, bm25, embs, label="split"):
    rows = []
    for i, q in enumerate(queries):
        if (i + 1) % 25 == 0:
            print(f"  [{label}] {i + 1}/{len(queries)}...")
        b_ctx, b_idx, ent = retrieve(q["question"], corpus, bm25, embs, mode="bm25")
        h_ctx, h_idx, _ = retrieve(q["question"], corpus, bm25, embs, mode="hybrid")
        rec_b = int(q["gold_doc_idx"] in b_idx)
        rec_h = int(q["gold_doc_idx"] in h_idx)
        m_flag = math_intent(q["question"])

        p_h_dir, c_h_dir, l_h_dir = call_direct(b_ctx, q["question"], SLM_MODEL, 0.10, 0.50)
        p_h_sbx, c_h_sbx, l_h_sbx, ok_h = call_sandbox(b_ctx, q["question"], SLM_MODEL, 0.10, 0.50)
        p_s_bm25, c_s_bm25, l_s_bm25, ok_s_bm25 = call_sandbox(b_ctx, q["question"], FRONTIER_MODEL, 2.00, 10.00)
        p_s_hyb, c_s_hyb, l_s_hyb, ok_s_hyb = call_sandbox(h_ctx, q["question"], FRONTIER_MODEL, 2.00, 10.00)

        rows.append({
            "qid": q["qid"],
            "ent": ent,
            "m_flag": m_flag,
            "recall_bm25": rec_b,
            "recall_hyb": rec_h,
            "acc_h_dir": standard_finqa_accuracy(p_h_dir, q["gold"], q["question"]),
            "cost_h_dir": c_h_dir,
            "lat_h_dir": l_h_dir,
            "acc_h_sbx": standard_finqa_accuracy(p_h_sbx, q["gold"], q["question"]),
                        "cost_h_sbx": c_h_sbx,
            "lat_h_sbx": l_h_sbx,
            "ok_h": int(ok_h),
            "acc_s_bm25": standard_finqa_accuracy(p_s_bm25, q["gold"], q["question"]),
            "cost_s_bm25": c_s_bm25,
            "lat_s_bm25": l_s_bm25,
            "ok_s_bm25": int(ok_s_bm25),
            "acc_s_hyb": standard_finqa_accuracy(p_s_hyb, q["gold"], q["question"]),
            "cost_s_hyb": c_s_hyb,
            "lat_s_hyb": l_s_hyb,
            "ok_s_hyb": int(ok_s_hyb),
        })
    return pd.DataFrame(rows)


def bootstrap_ci(arr, n_boot=5000):
    b_means = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    lo = round(float(np.percentile(b_means, 2.5)) * 100, 1)
    hi = round(float(np.percentile(b_means, 97.5)) * 100, 1)
    return lo, hi


def mcnemar_pvalue(a, b):
    b01 = int(np.sum((a == 1) & (b == 0)))
    b10 = int(np.sum((a == 0) & (b == 1)))
    if b01 + b10 == 0:
        return 1.0
    stat = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
    return float(1.0 - chi2.cdf(stat, df=1))


def eval_policy(df, tau):
    accs, costs, lats, escs = [], [], [], []
    for _, r in df.iterrows():
        if r["m_flag"] == 0 and r["ent"] <= tau:
            accs.append(r["acc_h_dir"])
            costs.append(r["cost_h_dir"])
            lats.append(r["lat_h_dir"])
            escs.append(0)
        elif r["ent"] <= tau:
            if r["ok_h"] == 1:
                accs.append(r["acc_h_sbx"])
                costs.append(r["cost_h_sbx"])
                lats.append(r["lat_h_sbx"])
                escs.append(0)
            else:
                accs.append(r["acc_s_hyb"])
                costs.append(r["cost_h_sbx"] + r["cost_s_hyb"])
                lats.append(r["lat_h_sbx"] + r["lat_s_hyb"])
                escs.append(1)
        else:
            accs.append(r["acc_s_hyb"])
            costs.append(r["cost_s_hyb"])
            lats.append(r["lat_s_hyb"])
            escs.append(1)
    return np.array(accs), np.array(costs), np.array(lats), np.array(escs)


if __name__ == "__main__":
    df_dev = collect_predictions(dev_queries, dev_corpus, dev_bm25, dev_embs, "DEV")
    df_dev.to_csv("fincop_dev_raw.csv", index=False)

    best_tau, best_util = 0.5, -1e9
    for tau in [0.2, 0.35, 0.5, 0.65, 0.8, 1.0]:
        accs, costs, _, _ = eval_policy(df_dev, tau)
        util = np.mean(accs) - 15.0 * np.mean(costs)
        if util > best_util:
            best_util, best_tau = util, tau
    print(f"\n[DEV TUNING] Selected tau* = {best_tau}")

    df_test = collect_predictions(test_queries, test_corpus, test_bm25, test_embs, "TEST")
    df_test.to_csv("fincop_test300_raw.csv", index=False)

    auroc = roc_auc_score(1 - df_test["acc_h_sbx"], df_test["ent"])
    print(
        f"[DIAGNOSTIC] Entropy AUROC for SLM+Sandbox Error: {auroc:.3f} | "
        f"BM25 Recall@{TOP_K}: {df_test['recall_bm25'].mean() * 100:.1f}% | "
        f"Hybrid Recall@{TOP_K}: {df_test['recall_hyb'].mean() * 100:.1f}%"
    )

    fc_acc, fc_cost, fc_lat, fc_esc = eval_policy(df_test, best_tau)
    cas_acc, cas_cost, cas_lat, cas_esc = eval_policy(df_test, 1.0)

    systems = [
        ("BM25 + Haiku Direct (No Sandbox)", df_test["acc_h_dir"].values, df_test["cost_h_dir"].values, df_test["lat_h_dir"].values, np.zeros(len(df_test))),
        ("BM25 + Haiku + Sandbox (No Fallback)", df_test["acc_h_sbx"].values, df_test["cost_h_sbx"].values, df_test["lat_h_sbx"].values, np.zeros(len(df_test))),
        ("BM25 + Sonnet + Sandbox (De-confounded)", df_test["acc_s_bm25"].values, df_test["cost_s_bm25"].values, df_test["lat_s_bm25"].values, np.ones(len(df_test))),
        ("Hybrid + Sonnet + Sandbox (Always-Frontier)", df_test["acc_s_hyb"].values, df_test["cost_s_hyb"].values, df_test["lat_s_hyb"].values, np.ones(len(df_test))),
        ("Exec-Cascade Only (tau=1.0, No Entropy)", cas_acc, cas_cost, cas_lat, cas_esc),
        (f"FinCop (Dev-Tuned tau*={best_tau})", fc_acc, fc_cost, fc_lat, fc_esc),
    ]

    summary = []
    for name, acc, cost, lat, esc in systems:
        lo, hi = bootstrap_ci(acc)
        p_val = mcnemar_pvalue(acc, df_test["acc_s_hyb"].values)
        summary.append({
            "System": name,
            "FinQA_Acc_Pct": round(float(np.mean(acc)) * 100, 1),
            "CI_95": f"[{lo}, {hi}]",
            "McNemar_p_vs_Frontier": round(p_val, 3),
            "Cost_Per_1k_USD": round(float(np.mean(cost)) * 1000, 2),
            "Mean_Lat_s": round(float(np.mean(lat)), 2),
            "Esc_Pct": round(float(np.mean(esc)) * 100, 1),
        })

    df_sum = pd.DataFrame(summary)
    print("\n=== RIGOROUS TABLE 1: FinQA TEST SPLIT (n=300, seed=42) ===")
    print(df_sum.to_string(index=False))
    df_sum.to_csv("fincop_rigorous_table1.csv", index=False)