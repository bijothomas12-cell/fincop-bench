import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import re
import sys
# Windows consoles default to cp1252 and crash on model output like "≈" or "÷"
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
from anthropic import Anthropic
from datasets import load_dataset
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from dotenv import load_dotenv
load_dotenv(override=True)

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

FRONTIER_MODEL = "claude-sonnet-5-5"  # $2.00 / $10.00 per 1M tokens
SLM_MODEL = "claude-haiku-5-5"        # $0.10 / $0.50 per 1M tokens

def first_text(resp):
    # Newer models may emit thinking blocks before the text block
    return next((b.text for b in resp.content if b.type == "text"), "")

# 1. Load FinQA Test Split via native Parquet repo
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

# 2. Build Hybrid Retriever (BM25 + BGE Dense)
bm25 = BM25Okapi([d.lower().split() for d in corpus])
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
doc_embs = embedder.encode(corpus, normalize_embeddings=True, show_progress_bar=True)

def score_entropy(scores):
    probs = np.exp(scores - np.max(scores))
    probs /= np.sum(probs)
    return float(-np.sum(probs * np.log(probs + 1e-12)))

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
    return "\n---\n".join([corpus[i] for i in top_idx]), score_entropy(scores[top_idx])

# 3. Neuro-Symbolic Python Sandbox Executor (Claude Frontier Tier)
def execute_neuro_symbolic(context, question, model=FRONTIER_MODEL):
    prompt = (
        "You are a financial compliance analyst. Write a short Python snippet that defines "
        "a variable `result` computing the exact numerical answer from the context.\n"
        "Output ONLY valid Python code inside ```python ... ``` blocks.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    resp = client.messages.create(
        model=model,
        max_tokens=1024,
        thinking={"type": "between_tools"},  # Sonnet 5.5: thinking off
        messages=[{"role": "user", "content": prompt}]
    )
    text = first_text(resp)
    code_match = re.search(r"```python\s*(.*?)\s*```", text, re.DOTALL)
    tokens = (resp.usage.input_tokens, resp.usage.output_tokens)

    if not code_match:
        return None, tokens, False

    local_env = {}
    try:
        exec(code_match.group(1), {"__builtins__": {}}, local_env)
        return local_env.get("result", None), tokens, True
    except Exception:
        return None, tokens, False

# 4. Run FinCop Joint Entropy + Math Gating with Claude Models
def run_fincop_sample(n_eval=30, entropy_thresh=1.05):
    logs = []
    for q in queries[:n_eval]:
        bm25_ctx, ent = retrieve_context(q["question"], mode="bm25", top_k=3)
        needs_math = bool(re.search(r"(percent|%|ratio|change|difference|total|average|growth)", q["question"].lower()))

        if ent <= entropy_thresh and not needs_math:
            tier = "SLM-Tier (Haiku + BM25)"
            resp = client.messages.create(
                model=SLM_MODEL,
                max_tokens=300,
                thinking={"type": "disabled"},
                messages=[{"role": "user", "content": f"Context:\n{bm25_ctx}\n\nAnswer concisely: {q['question']}"}]
            )
            pred = first_text(resp).strip()
            cost = (resp.usage.input_tokens * 0.10 + resp.usage.output_tokens * 0.50) / 1e6
            compliant = True
        else:
            tier = "Frontier-Tier (Sonnet + Hybrid + Sandbox)"
            hyb_ctx, _ = retrieve_context(q["question"], mode="hybrid", top_k=3)
            pred, (in_tok, out_tok), compliant = execute_neuro_symbolic(hyb_ctx, q["question"])
            cost = (in_tok * 2.00 + out_tok * 10.00) / 1e6

        logs.append({
            "qid": q["qid"],
            "routed_tier": tier,
            "bm25_entropy": round(ent, 3),
            "needs_math": needs_math,
            "compliant_exec": int(compliant),
            "cost_usd": round(cost, 6),
            "prediction": str(pred),
            "gold": q["gold_answer"]
        })

    df = pd.DataFrame(logs)
    print(df[["qid", "routed_tier", "bm25_entropy", "compliant_exec", "cost_usd", "prediction", "gold"]].head(10))
    print(f"\nAvg Cost per 1k Queries: ${df['cost_usd'].mean() * 1000:.2f}")
    print(f"Frontier Escalation Rate: {(df['routed_tier'] != 'SLM-Tier (Haiku + BM25)').mean() * 100:.1f}%")
    df.to_csv("fincop_claude_pilot.csv", index=False)
    print("Saved 'fincop_claude_pilot.csv'!")

if __name__ == "__main__":
    run_fincop_sample(n_eval=30)
