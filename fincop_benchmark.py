import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import re
import time
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from anthropic import Anthropic
from datasets import load_dataset
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

load_dotenv(override=True)
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

SLM_MODEL = "claude-haiku-5-5"
FRONTIER_MODEL = "claude-sonnet-5-5"

# 1. Load FinQA Test Split
print("Loading FinQA Parquet dataset...")
ds = load_dataset("ChanceFocus/flare-finqa", split="test[:100]")

corpus, queries = [], []
for idx, row in enumerate(ds):
    full_ctx = row["query"].replace("Please answer the given financial question based on the context.", "").strip()
    corpus.append(full_ctx)
    queries.append({
        "qid": row["id"],
        "question": row["text"].strip(),
        "gold_answer": str(row["answer"]).strip(),
        "gold_idx": idx
    })

# 2. Build BM25 + BGE Dense Indexes
bm25 = BM25Okapi([d.lower().split() for d in corpus])
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
doc_embs = embedder.encode(corpus, normalize_embeddings=True, show_progress_bar=False)

def normalized_entropy(scores):
    """Min-max normalize top-k scores before softmax so entropy spans [0, 1]."""
    if np.ptp(scores) < 1e-9:
        return 1.0
    norm = (scores - np.min(scores)) / (np.ptp(scores) + 1e-9)
    probs = np.exp(norm * 3.0)
    probs /= np.sum(probs)
    ent = -np.sum(probs * np.log(probs + 1e-12))
    return float(ent / np.log(len(scores)))

def retrieve_context(query, mode="hybrid", top_k=3):
    b_raw = bm25.get_scores(query.lower().split())
    if mode == "bm25":
        scores = b_raw
    else:
        d_raw = np.dot(doc_embs, embedder.encode([query], normalize_embeddings=True).T).flatten()
        if mode == "dense":
            scores = d_raw
        else:
            b_norm = (b_raw - b_raw.min()) / (np.ptp(b_raw) + 1e-9)
            d_norm = (d_raw - d_raw.min()) / (np.ptp(d_raw) + 1e-9)
            scores = 0.5 * b_norm + 0.5 * d_norm

    top_idx = np.argsort(scores)[::-1][:top_k]
    return "\n---\n".join([corpus[i] for i in top_idx]), normalized_entropy(scores[top_idx])

def first_text(resp):
    for block in resp.content:
        if getattr(block, "type", None) == "text":
            return block.text
    return ""

# 3. Scale-Invariant Financial Verifier (Handles 14.46% vs 0.1446 & Yes/No)
def grade_prediction(pred, gold):
    pred_s = str(pred).strip().lower()
    gold_s = str(gold).strip().lower()

    if gold_s in ("yes", "no"):
        return int(pred_s.startswith(gold_s))

    try:
        g_num = float(re.sub(r"[^\d.\-]", "", gold_s))
        nums = re.findall(r"-?\d+\.?\d*", pred_s.replace(",", ""))
        if not nums:
            return 0
        p_num = float(nums[-1])
        for scale in (1.0, 0.01, 100.0):
            if abs((p_num * scale) - g_num) <= max(1e-2, 0.015 * abs(g_num)):
                return 1
        return 0
    except Exception:
        return int(gold_s in pred_s)

# 4. Direct Text Inference vs. Neuro-Symbolic Python Sandbox
def run_direct(context, question, model, in_rate, out_rate):
    t0 = time.perf_counter()
    resp = client.messages.create(
        model=model,
        max_tokens=200,
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nGive ONLY the final concise answer (number or yes/no): {question}"}]
    )
    lat = time.perf_counter() - t0
    pred = first_text(resp).strip()
    cost = (resp.usage.input_tokens * in_rate + resp.usage.output_tokens * out_rate) / 1e6
    return pred, cost, lat, True

def run_sandbox(context, question, model, in_rate, out_rate):
    t0 = time.perf_counter()
    prompt = (
        "You are a financial compliance analyst. Write a short Python snippet defining "
        "a variable `result` computing the exact numerical answer from the context.\n"
        "If the question asks for a percentage, express `result` as a decimal (e.g., 14.5% -> 0.145).\n"
        "Output ONLY valid Python code inside ```python ... ``` blocks.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    resp = client.messages.create(
        model=model,
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}]
    )
    lat = time.perf_counter() - t0
    text = first_text(resp)
    cost = (resp.usage.input_tokens * in_rate + resp.usage.output_tokens * out_rate) / 1e6

    code_match = re.search(r"```python\s*(.*?)\s*```", text, re.DOTALL)
    if not code_match:
        return None, cost, lat, False

    local_env = {}
    try:
        exec(code_match.group(1), {"__builtins__": {}}, local_env)
        res = local_env.get("result", None)
        return res, cost, lat, (res is not None)
    except Exception:
        return None, cost, lat, False

# 5. Evaluate All 4 Systems Across n_eval Queries
def run_benchmark(n_eval=50, entropy_thresh=0.45):
    systems = ["BM25-Only (Haiku)", "Dense-Only (Haiku)", "Always-Frontier (Sonnet+Sandbox)", "FinCop (3-Tier Cascade)"]
    records = []

    for q in queries[:n_eval]:
        # Baseline 1: BM25-Only + SLM
        bm25_ctx, ent = retrieve_context(q["question"], mode="bm25", top_k=3)
        p1, c1, l1, comp1 = run_direct(bm25_ctx, q["question"], SLM_MODEL, 0.10, 0.50)
        records.append({"system": systems[0], "qid": q["qid"], "correct": grade_prediction(p1, q["gold_answer"]), "compliant": int(comp1), "cost": c1, "latency": l1, "escalated": 0})

        # Baseline 2: Dense-Only + SLM
        dense_ctx, _ = retrieve_context(q["question"], mode="dense", top_k=3)
        p2, c2, l2, comp2 = run_direct(dense_ctx, q["question"], SLM_MODEL, 0.10, 0.50)
        records.append({"system": systems[1], "qid": q["qid"], "correct": grade_prediction(p2, q["gold_answer"]), "compliant": int(comp2), "cost": c2, "latency": l2, "escalated": 0})

        # Baseline 3: Always-Frontier (Hybrid + Sonnet + Sandbox)
        hyb_ctx, _ = retrieve_context(q["question"], mode="hybrid", top_k=3)
        p3, c3, l3, comp3 = run_sandbox(hyb_ctx, q["question"], FRONTIER_MODEL, 2.00, 10.00)
        records.append({"system": systems[2], "qid": q["qid"], "correct": grade_prediction(p3, q["gold_answer"]), "compliant": int(comp3), "cost": c3, "latency": l3, "escalated": 1})

        # System 4: FinCop 3-Tier Cascade
        needs_math = bool(re.search(r"(percent|%|ratio|change|difference|total|average|growth|sum|how much|what was the)", q["question"].lower()))
        if not needs_math and ent <= entropy_thresh:
            # Tier 1: SLM Direct
            p4, c4, l4, comp4, esc = p1, c1, l1, comp1, 0
        elif ent <= entropy_thresh:
            # Tier 2: SLM + Python Sandbox (Cheap Math Verification)
            p4, c4, l4, comp4 = run_sandbox(bm25_ctx, q["question"], SLM_MODEL, 0.10, 0.50)
            esc = 0
            if not comp4:  # Fallback to Tier 3 if SLM code fails
                p4_f, c4_f, l4_f, comp4 = run_sandbox(hyb_ctx, q["question"], FRONTIER_MODEL, 2.00, 10.00)
                p4, c4, l4, esc = p4_f, c4 + c4_f, l4 + l4_f, 1
        else:
            # Tier 3: Frontier + Hybrid + Sandbox
            p4, c4, l4, comp4, esc = p3, c3, l3, comp3, 1

        records.append({"system": systems[3], "qid": q["qid"], "correct": grade_prediction(p4, q["gold_answer"]), "compliant": int(comp4), "cost": c4, "latency": l4, "escalated": esc})

    df = pd.DataFrame(records)
    df.to_csv("fincop_detailed_logs.csv", index=False)

    summary = df.groupby("system", sort=False).agg(
        Accuracy_Pct=("correct", lambda x: round(x.mean() * 100, 1)),
        Compliance_Pct=("compliant", lambda x: round(x.mean() * 100, 1)),
        Cost_Per_1k_USD=("cost", lambda x: round(x.mean() * 1000, 2)),
        Avg_Latency_s=("latency", lambda x: round(x.mean(), 2)),
        Frontier_Esc_Pct=("escalated", lambda x: round(x.mean() * 100, 1))
    ).reset_index()

    print("\n=== TABLE 1: FINCOP BENCHMARK RESULTS (FinQA, n=50) ===")
    print(summary.to_string(index=False))
    summary.to_csv("fincop_table1_summary.csv", index=False)
    print("\nSaved 'fincop_table1_summary.csv' and 'fincop_detailed_logs.csv'!")

if __name__ == "__main__":
    run_benchmark(n_eval=50)
