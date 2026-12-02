import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import ast
import re
import sys
import time
import json
import hashlib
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

rng = np.random.default_rng(SEED)
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")


def load_flare_split(hf_name, split_name, n_samples, prefix):
    ds = load_dataset(hf_name, split=split_name)
    idx = rng.choice(len(ds), size=min(n_samples, len(ds)), replace=False)
    corpus, items = [], []
    for new_i, orig_i in enumerate(idx):
        row = ds[int(orig_i)]
        raw_q = str(row.get("query", ""))
        ctx = re.sub(r"^Please answer the given financial question.*?\n", "", raw_q).strip()
        corpus.append(ctx)
        items.append({
            "qid": f"{prefix}_{row.get('id', new_i)}",
            "question": str(row.get("text", "")).strip(),
            "gold": str(row.get("answer", "")).strip(),
            "gold_doc_idx": new_i,
        })
    bm25 = BM25Okapi([d.lower().split() for d in corpus])
    embs = embedder.encode(corpus, normalize_embeddings=True, show_progress_bar=False)
    return corpus, items, bm25, embs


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


MATH_PATTERN = re.compile(
    r"\b(percent|percentage|ratio|change|difference|total|average|mean|growth|increase|decrease|sum|proportion|margin|return|rate|how much|what was the)\b|%",
    re.IGNORECASE,
)
RISK_PATTERN = re.compile(
    r"\b(capital adequacy|tier 1|debt-to-equity|leverage|covenant|solvency|liquidity|impairment|net loss|regulatory|allowance for credit|provision)\b",
    re.IGNORECASE,
)


def math_intent(question):
    return int(bool(MATH_PATTERN.search(question)))


def risk_impact(question):
    return int(bool(RISK_PATTERN.search(question)))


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
            return None, flags, []
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        if not data.get("ok"):
            return None, flags, []
        result_val = float(data["result"])
        flags["V_exec"] = True
    except Exception:
        return None, flags, []

    try:
        literals, has_div, has_sub, has_scale_mult = extract_ast_features(code_str)
    except Exception:
        return result_val, flags, []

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

    return result_val, flags, non_trivial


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
        return None, "", {"V_exec": False, "V_evid": False, "V_unit": False, "V_sem": False}, [], cost, lat
    code = m.group(1).strip()
    val, flags, lits = run_4d_verification(code, context, question)
    return val, code, flags, lits, cost, lat
def collect_split(queries, corpus, bm25, embs, label="split"):
    rows = []
    for i, q in enumerate(queries):
        if (i + 1) % 25 == 0:
            print(f"  [{label}] {i + 1}/{len(queries)}...")
        b_ctx, b_idx, b_scores, ent = retrieve(q["question"], corpus, bm25, embs, mode="bm25")
        h_ctx, h_idx, h_scores, _ = retrieve(q["question"], corpus, bm25, embs, mode="hybrid")
        m_flag = math_intent(q["question"])
        i_flag = risk_impact(q["question"])

        p_h_dir, c_h_dir, l_h_dir = call_direct(b_ctx, q["question"], SLM_MODEL, 0.10, 0.50)
        v_h, code_h, flg_h, lit_h, c_h_sbx, l_h_sbx = call_4d_program(b_ctx, q["question"], SLM_MODEL, 0.10, 0.50)
        v_sb, code_sb, flg_sb, lit_sb, c_s_bm25, l_s_bm25 = call_4d_program(b_ctx, q["question"], FRONTIER_MODEL, 2.00, 10.00)
        v_sh, code_sh, flg_sh, lit_sh, c_s_hyb, l_s_hyb = call_4d_program(h_ctx, q["question"], FRONTIER_MODEL, 2.00, 10.00)

        pass_4d_h = int(all(flg_h.values()))
        exec_only_h = int(flg_h["V_exec"])

        rows.append({
            "qid": q["qid"],
            "question": q["question"],
            "gold": q["gold"],
            "ent": ent,
            "m_flag": m_flag,
            "i_flag": i_flag,
            "recall_bm25": int(q["gold_doc_idx"] in b_idx),
            "recall_hyb": int(q["gold_doc_idx"] in h_idx),
            "top_doc_ids": json.dumps(h_idx.tolist()),
            "acc_h_dir": standard_finqa_accuracy(p_h_dir, q["gold"], q["question"]),
            "cost_h_dir": c_h_dir,
            "lat_h_dir": l_h_dir,
            "pred_h_sbx": v_h,
            "code_h": code_h,
            "flags_h": json.dumps(flg_h),
            "lits_h": json.dumps(lit_h),
            "acc_h_sbx": standard_finqa_accuracy(v_h, q["gold"], q["question"]),
            "cost_h_sbx": c_h_sbx,
            "lat_h_sbx": l_h_sbx,
            "exec_only_h": exec_only_h,
            "pass_4d_h": pass_4d_h,
            "acc_s_bm25": standard_finqa_accuracy(v_sb, q["gold"], q["question"]),
            "cost_s_bm25": c_s_bm25,
            "lat_s_bm25": l_s_bm25,
            "pred_s_hyb": v_sh,
            "code_sh": code_sh,
            "flags_sh": json.dumps(flg_sh),
            "lits_sh": json.dumps(lit_sh),
            "acc_s_hyb": standard_finqa_accuracy(v_sh, q["gold"], q["question"]),
            "cost_s_hyb": c_s_hyb,
            "lat_s_hyb": l_s_hyb,
        })
    return pd.DataFrame(rows)


def eval_fincop_policy(df, tau, use_4d=True, emit_audit=False):
    accs, costs, lats, escs, tiers, audits = [], [], [], [], [], []
    for _, r in df.iterrows():
        u_eff = min(1.0, r["ent"] + 0.15 * r["i_flag"])
        gate_col = "pass_4d_h" if use_4d else "exec_only_h"

        if r["m_flag"] == 0 and u_eff <= tau and r["i_flag"] == 0:
            accs.append(r["acc_h_dir"])
            costs.append(r["cost_h_dir"])
            lats.append(r["lat_h_dir"])
            escs.append(0)
            tiers.append("Tier1_SLM_Direct")
            used_model, used_code, used_flags, used_lits, used_pred = SLM_MODEL, "DIRECT_TEXT", "{}", "[]", "DIRECT"
        elif u_eff <= tau:
            if r[gate_col] == 1:
                accs.append(r["acc_h_sbx"])
                costs.append(r["cost_h_sbx"])
                lats.append(r["lat_h_sbx"])
                escs.append(0)
                tiers.append("Tier2_SLM_4D")
                used_model, used_code, used_flags, used_lits, used_pred = SLM_MODEL, r["code_h"], r["flags_h"], r["lits_h"], r["pred_h_sbx"]
            else:
                accs.append(r["acc_s_hyb"])
                costs.append(r["cost_h_sbx"] + r["cost_s_hyb"])
                lats.append(r["lat_h_sbx"] + r["lat_s_hyb"])
                escs.append(1)
                tiers.append("Tier3_Escalated_4DFail")
                used_model, used_code, used_flags, used_lits, used_pred = FRONTIER_MODEL, r["code_sh"], r["flags_sh"], r["lits_sh"], r["pred_s_hyb"]
        else:
            accs.append(r["acc_s_hyb"])
            costs.append(r["cost_s_hyb"])
            lats.append(r["lat_s_hyb"])
            escs.append(1)
            tiers.append("Tier3_Escalated_RiskEntropy")
            used_model, used_code, used_flags, used_lits, used_pred = FRONTIER_MODEL, r["code_sh"], r["flags_sh"], r["lits_sh"], r["pred_s_hyb"]

        if emit_audit:
            payload = f"{r['qid']}|{used_model}|{used_code}|{used_pred}"
            audits.append({
                "1_qid": r["qid"],
                "2_retrieved_doc_indices": json.loads(r["top_doc_ids"]),
                "3_extracted_literals": json.loads(used_lits),
                "4_risk_impact_flag": int(r["i_flag"]),
                "5_python_program": used_code,
                "6_generator_model": used_model,
                "7_4d_verification": json.loads(used_flags),
                "8_reproducibility_sha256": hashlib.sha256(payload.encode()).hexdigest(),
                "tier_path": tiers[-1],
                "predicted_value": used_pred,
                "correct": int(accs[-1]),
            })
    return np.array(accs), np.array(costs), np.array(lats), np.array(escs), tiers, audits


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


def summarize_dataset(df, tau, dataset_name, emit_audit=False):
    auroc = roc_auc_score(1 - df["acc_h_sbx"], df["ent"])
    print(f"\n[{dataset_name}] Entropy AUROC={auroc:.3f} | BM25 R@5={df['recall_bm25'].mean()*100:.1f}% | Hybrid R@5={df['recall_hyb'].mean()*100:.1f}%")

    c2_acc, c2_cost, c2_lat, c2_esc = [], [], [], []
    for _, r in df.iterrows():
        if r["pass_4d_h"] == 1:
            c2_acc.append(r["acc_h_sbx"]); c2_cost.append(r["cost_h_sbx"]); c2_lat.append(r["lat_h_sbx"]); c2_esc.append(0)
        else:
            c2_acc.append(r["acc_s_hyb"]); c2_cost.append(r["cost_h_sbx"] + r["cost_s_hyb"]); c2_lat.append(r["lat_h_sbx"] + r["lat_s_hyb"]); c2_esc.append(1)

    f_exec_acc, f_exec_cost, f_exec_lat, f_exec_esc, _, _ = eval_fincop_policy(df, tau, use_4d=False, emit_audit=False)
    fc_acc, fc_cost, fc_lat, fc_esc, fc_tiers, audits = eval_fincop_policy(df, tau, use_4d=True, emit_audit=emit_audit)

    if emit_audit:
        with open(f"fincop_audit_{dataset_name.lower()}.jsonl", "w", encoding="utf-8") as f:
            for rec in audits:
                f.write(json.dumps(rec) + "\n")
        tier_df = pd.DataFrame({"tier": fc_tiers, "acc": fc_acc, "cost": fc_cost})
        print(f"\n[{dataset_name}] Per-Tier Breakdown:")
        print(tier_df.groupby("tier").agg(Count=("acc", "count"), Acc_Pct=("acc", lambda x: round(x.mean()*100, 1)), Mean_Cost_USD=("cost", lambda x: round(x.mean()*1000, 2))))

    rows = []
    configs = [
        ("1. Single-Tier Haiku Direct (BM25)", df["acc_h_dir"].values, df["cost_h_dir"].values, df["lat_h_dir"].values, np.zeros(len(df))),
        ("2. Single-Tier Haiku + 4D-Python (No Fallback)", df["acc_h_sbx"].values, df["cost_h_sbx"].values, df["lat_h_sbx"].values, np.zeros(len(df))),
        ("3. De-confounded Sonnet + 4D-Python (BM25)", df["acc_s_bm25"].values, df["cost_s_bm25"].values, df["lat_s_bm25"].values, np.ones(len(df))),
        ("4. Always-Frontier Sonnet + 4D-Python (Hybrid)", df["acc_s_hyb"].values, df["cost_s_hyb"].values, df["lat_s_hyb"].values, np.ones(len(df))),
        ("5. Two-Tier Cascade (Haiku+4D -> Sonnet+4D)", np.array(c2_acc), np.array(c2_cost), np.array(c2_lat), np.array(c2_esc)),
        (f"6a. FinCop (Exec-Only Gate, tau={tau})", f_exec_acc, f_exec_cost, f_exec_lat, f_exec_esc),
        (f"6b. FinCop (Full 3-Tier + 4D-Verify, tau={tau})", fc_acc, fc_cost, fc_lat, fc_esc),
    ]
    for name, acc, cost, lat, esc in configs:
        lo, hi = bootstrap_ci(acc)
        p_val = mcnemar_pvalue(acc, df["acc_s_hyb"].values)
        rows.append({
            "Dataset": dataset_name,
            "Architecture": name,
            "Acc_Pct": round(float(np.mean(acc)) * 100, 1),
            "CI_95": f"[{lo}, {hi}]",
            "McNemar_p": round(p_val, 3),
            "Cost_1k_USD": round(float(np.mean(cost)) * 1000, 2),
            "Lat_s": round(float(np.mean(lat)), 2),
            "Esc_Pct": round(float(np.mean(esc)) * 100, 1),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("Loading FinQA (dev=100, test=300) and ConvFinQA (test=150)...")
    dev_c, dev_q, dev_b, dev_e = load_flare_split("ChanceFocus/flare-finqa", "valid", 100, "finqa_dev")
    test_c, test_q, test_b, test_e = load_flare_split("ChanceFocus/flare-finqa", "test", 300, "finqa_test")
    conv_c, conv_q, conv_b, conv_e = load_flare_split("ChanceFocus/flare-convfinqa", "test", 150, "convfinqa")

    df_dev = collect_split(dev_q, dev_c, dev_b, dev_e, "FINQA_DEV")
    df_dev.to_csv("fincop_v2_dev.csv", index=False)

    best_tau, best_util = 0.5, -1e9
    for tau in [0.20, 0.35, 0.50, 0.65, 0.80, 1.00]:
        accs, costs, _, _, _, _ = eval_fincop_policy(df_dev, tau, use_4d=True)
        util = np.mean(accs) - 15.0 * np.mean(costs)
        if util > best_util:
            best_util, best_tau = util, tau
    print(f"\n[DEV TUNING] Frozen optimal threshold tau* = {best_tau}")

    df_finqa_test = collect_split(test_q, test_c, test_b, test_e, "FINQA_TEST")
    df_finqa_test.to_csv("fincop_v2_finqa_test300.csv", index=False)

    df_conv_test = collect_split(conv_q, conv_c, conv_b, conv_e, "CONVFINQA_TEST")
    df_conv_test.to_csv("fincop_v2_convfinqa_test150.csv", index=False)
res_finqa = summarize_dataset(df_finqa_test, best_tau, "FinQA_n300", emit_audit=True)
res_conv = summarize_dataset(df_conv_test, best_tau, "ConvFinQA_n150", emit_audit=True)
full_results = pd.concat([res_finqa, res_conv], ignore_index=True)
print("\n================ FINAL RIGOROUS BENCHMARK RESULTS ================")
print(full_results.to_string(index=False))
full_results.to_csv("fincop_v2_summary_tables.csv", index=False)
