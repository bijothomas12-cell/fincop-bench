import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import re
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

print("Loading ConvFinQA Parquet dataset (n=200)...")
ds = load_dataset("ChanceFocus/flare-convfinqa", split="test[:200]")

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

bm25 = BM25Okapi([d.lower().split() for d in corpus])
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
doc_embs = embedder.encode(corpus, normalize_embeddings=True, show_progress_bar=False)

def normalized_entropy(scores):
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

def run_direct(context, question, model, in_rate, out_rate):
    resp = client.messages.create(
        model=model,
        max_tokens=200,
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nGive ONLY the final concise answer (number or yes/no): {question}"}]
    )
    pred = first_text(resp).strip()
    cost = (resp.usage.input_tokens * in_rate + resp.usage.output_tokens * out_rate) / 1e6
    return pred, cost, True

def run_sandbox(context, question, model, in_rate, out_rate):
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
    text = first_text(resp)
    cost = (resp.usage.input_tokens * in_rate + resp.usage.output_tokens * out_rate) / 1e6
    code_match = re.search(r"```python\s*(.*?)\s*```", text, re.DOTALL)
    if not code_match:
        return None, cost, False
    local_env = {}
    try:
        exec(code_match.group(1), {"__builtins__": {}}, local_env)
        res = local_env.get("result", None)
        return res, cost, (res is not None)
    except Exception:
        return None, cost, False

def run_convfinqa(n_eval=200, tau=0.80):
    rows = []
    for i, q in enumerate(queries[:n_eval]):
        if (i + 1) % 25 == 0:
            print(f"  Processed {i + 1}/{n_eval} ConvFinQA queries...")
        bm25_ctx, ent = retrieve_context(q["question"], mode="bm25", top_k=3)
        hyb_ctx, _ = retrieve_context(q["question"], mode="hybrid", top_k=3)
        needs_math = bool(re.search(r"(percent|%|ratio|change|difference|total|average|growth|sum|how much|what was the)", q["question"].lower()))

        p_slm_dir, c_slm_dir, _ = run_direct(bm25_ctx, q["question"], SLM_MODEL, 0.10, 0.50)
        p_frt_sbx, c_frt_sbx, comp_frt = run_sandbox(hyb_ctx, q["question"], FRONTIER_MODEL, 2.00, 10.00)

        # FinCop 3-Tier Cascade at optimal tau=0.80
        if not needs_math and ent <= tau:
            p_fc, c_fc, comp_fc, esc = p_slm_dir, c_slm_dir, True, 0
        elif ent <= tau:
            p_fc, c_fc, comp_fc = run_sandbox(bm25_ctx, q["question"], SLM_MODEL, 0.10, 0.50)
            esc = 0
            if not comp_fc:
                p_fc, c_f2, comp_fc = p_frt_sbx, c_frt_sbx, comp_frt
                c_fc += c_f2
                esc = 1
        else:
            p_fc, c_fc, comp_fc, esc = p_frt_sbx, c_frt_sbx, comp_frt, 1

        rows.append({"system": "BM25-Only (Haiku)", "acc": grade_prediction(p_slm_dir, q["gold_answer"]), "comp": 1, "cost": c_slm_dir, "esc": 0})
        rows.append({"system": "Always-Frontier (Sonnet+Sbx)", "acc": grade_prediction(p_frt_sbx, q["gold_answer"]), "comp": int(comp_frt), "cost": c_frt_sbx, "esc": 1})
        rows.append({"system": "FinCop (3-Tier, tau=0.80)", "acc": grade_prediction(p_fc, q["gold_answer"]), "comp": int(comp_fc), "cost": c_fc, "esc": esc})

    df = pd.DataFrame(rows)
    summary = df.groupby("system", sort=False).agg(
        Accuracy_Pct=("acc", lambda x: round(x.mean() * 100, 1)),
        Compliance_Pct=("comp", lambda x: round(x.mean() * 100, 1)),
        Cost_Per_1k_USD=("cost", lambda x: round(x.mean() * 1000, 2)),
        Frontier_Esc_Pct=("esc", lambda x: round(x.mean() * 100, 1))
    ).reset_index()
    print("\n=== CONVFINQA BENCHMARK RESULTS (n=200, tau=0.80) ===")
    print(summary.to_string(index=False))
    summary.to_csv("fincop_convfinqa_summary.csv", index=False)

if __name__ == "__main__":
    run_convfinqa(n_eval=200, tau=0.80)
