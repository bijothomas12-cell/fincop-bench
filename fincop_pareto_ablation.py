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

print("Loading FinQA Parquet dataset (n=200)...")
ds = load_dataset("ChanceFocus/flare-finqa", split="test[:200]")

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

def run_experiments(n_eval=200):
    cache = []
    print(f"Running API evaluations across {n_eval} queries (cached for instant Pareto sweep)...")
    for i, q in enumerate(queries[:n_eval]):
        if (i + 1) % 25 == 0:
            print(f"  Processed {i + 1}/{n_eval} queries...")
        bm25_ctx, ent = retrieve_context(q["question"], mode="bm25", top_k=3)
        hyb_ctx, _ = retrieve_context(q["question"], mode="hybrid", top_k=3)
        needs_math = bool(re.search(r"(percent|%|ratio|change|difference|total|average|growth|sum|how much|what was the)", q["question"].lower()))

        p_slm_dir, c_slm_dir, _ = run_direct(bm25_ctx, q["question"], SLM_MODEL, 0.10, 0.50)
        p_slm_sbx, c_slm_sbx, comp_slm = run_sandbox(bm25_ctx, q["question"], SLM_MODEL, 0.10, 0.50)
        p_frt_dir, c_frt_dir, _ = run_direct(hyb_ctx, q["question"], FRONTIER_MODEL, 2.00, 10.00)
        p_frt_sbx, c_frt_sbx, comp_frt = run_sandbox(hyb_ctx, q["question"], FRONTIER_MODEL, 2.00, 10.00)

        cache.append({
            "qid": q["qid"], "ent": ent, "needs_math": needs_math,
            "acc_slm_dir": grade_prediction(p_slm_dir, q["gold_answer"]), "cost_slm_dir": c_slm_dir,
            "acc_slm_sbx": grade_prediction(p_slm_sbx, q["gold_answer"]), "cost_slm_sbx": c_slm_sbx, "comp_slm": int(comp_slm),
            "acc_frt_dir": grade_prediction(p_frt_dir, q["gold_answer"]), "cost_frt_dir": c_frt_dir,
            "acc_frt_sbx": grade_prediction(p_frt_sbx, q["gold_answer"]), "cost_frt_sbx": c_frt_sbx, "comp_frt": int(comp_frt),
        })

    df_c = pd.DataFrame(cache)
    df_c.to_csv("fincop_200_raw_cache.csv", index=False)

    # 1. Pareto Threshold Sweep (Figure 2 Data)
    pareto_rows = []
    for tau in [0.15, 0.30, 0.45, 0.60, 0.80, 1.00]:
        accs, costs, escs = [], [], []
        for _, r in df_c.iterrows():
            if not r["needs_math"] and r["ent"] <= tau:
                accs.append(r["acc_slm_dir"]); costs.append(r["cost_slm_dir"]); escs.append(0)
            elif r["ent"] <= tau:
                if r["comp_slm"] == 1:
                    accs.append(r["acc_slm_sbx"]); costs.append(r["cost_slm_sbx"]); escs.append(0)
                else:
                    accs.append(r["acc_frt_sbx"]); costs.append(r["cost_slm_sbx"] + r["cost_frt_sbx"]); escs.append(1)
            else:
                accs.append(r["acc_frt_sbx"]); costs.append(r["cost_frt_sbx"]); escs.append(1)
        pareto_rows.append({
            "Entropy_Tau": tau,
            "Accuracy_Pct": round(np.mean(accs) * 100, 1),
            "Cost_Per_1k_USD": round(np.mean(costs) * 1000, 2),
            "Frontier_Esc_Pct": round(np.mean(escs) * 100, 1)
        })

    df_pareto = pd.DataFrame(pareto_rows)
    print("\n=== FIGURE 2 DATA: PARETO COST-ACCURACY SWEEP (n=200) ===")
    print(df_pareto.to_string(index=False))
    df_pareto.to_csv("fincop_pareto_curve.csv", index=False)

    # 2. Component Ablation Study (Table 2 Data at tau=0.45)
    tau = 0.45
    ablations = []
    # Full FinCop
    r_full = df_pareto[df_pareto["Entropy_Tau"] == tau].iloc[0]
    ablations.append({"Variant": "FinCop (Full 3-Tier Neuro-Symbolic)", "Accuracy_Pct": r_full["Accuracy_Pct"], "Cost_Per_1k_USD": r_full["Cost_Per_1k_USD"], "Frontier_Esc_Pct": r_full["Frontier_Esc_Pct"]})

    # w/o Python Sandbox (Direct Text Generation Only)
    accs_nosbx, costs_nosbx, escs_nosbx = [], [], []
    for _, r in df_c.iterrows():
        if r["ent"] <= tau:
            accs_nosbx.append(r["acc_slm_dir"]); costs_nosbx.append(r["cost_slm_dir"]); escs_nosbx.append(0)
        else:
            accs_nosbx.append(r["acc_frt_dir"]); costs_nosbx.append(r["cost_frt_dir"]); escs_nosbx.append(1)
    ablations.append({"Variant": "w/o Python Sandbox (Direct Text)", "Accuracy_Pct": round(np.mean(accs_nosbx)*100, 1), "Cost_Per_1k_USD": round(np.mean(costs_nosbx)*1000, 2), "Frontier_Esc_Pct": round(np.mean(escs_nosbx)*100, 1)})

    # w/o Tier 2 SLM Sandbox (2-Tier: Haiku Direct -> Sonnet Sandbox)
    accs_2t, costs_2t, escs_2t = [], [], []
    for _, r in df_c.iterrows():
        if not r["needs_math"] and r["ent"] <= tau:
            accs_2t.append(r["acc_slm_dir"]); costs_2t.append(r["cost_slm_dir"]); escs_2t.append(0)
        else:
            accs_2t.append(r["acc_frt_sbx"]); costs_2t.append(r["cost_frt_sbx"]); escs_2t.append(1)
    ablations.append({"Variant": "w/o Tier-2 SLM Sandbox (2-Tier Only)", "Accuracy_Pct": round(np.mean(accs_2t)*100, 1), "Cost_Per_1k_USD": round(np.mean(costs_2t)*1000, 2), "Frontier_Esc_Pct": round(np.mean(escs_2t)*100, 1)})

    df_ab = pd.DataFrame(ablations)
    print("\n=== TABLE 2: ABLATION STUDY (n=200, tau=0.45) ===")
    print(df_ab.to_string(index=False))
    df_ab.to_csv("fincop_ablation_table2.csv", index=False)

if __name__ == "__main__":
    run_experiments(n_eval=200)
