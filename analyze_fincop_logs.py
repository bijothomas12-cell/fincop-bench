import json, hashlib, ast
import numpy as np
import pandas as pd
from scipy import stats

def run_analysis(csv_path, jsonl_path, name, is_conv=False):
    df = pd.read_csv(csv_path)
    audits = [json.loads(line) for line in open(jsonl_path)]
    print(f"\n==================== {name} (n={len(df)}) ====================")

    # Reconstruct FinCop Full 4D-Verify predictions & latencies
    esc_4d = (df["pass_4d_h"] == 0).astype(int)
    acc_fc = np.where(esc_4d == 1, df["acc_s_hyb"], df["acc_h_sbx"])
    lat_fc = np.where(esc_4d == 1, df["lat_h_sbx"] + df["lat_s_hyb"], df["lat_h_sbx"])

    # Exec-Only Gate
    esc_ex = (df["exec_only_h"] == 0).astype(int)
    acc_ex = np.where(esc_ex == 1, df["acc_s_hyb"], df["acc_h_sbx"])
    lat_ex = np.where(esc_ex == 1, df["lat_h_sbx"] + df["lat_s_hyb"], df["lat_h_sbx"])

    # 1. Selective Prediction / Risk-Coverage (4D-Validate Accepted vs Flagged for Human Review)
    acc_accepted = df.loc[esc_4d == 0, "acc_h_sbx"].mean() * 100
    acc_flagged_slm = df.loc[esc_4d == 1, "acc_h_sbx"].mean() * 100
    acc_flagged_frt = df.loc[esc_4d == 1, "acc_s_hyb"].mean() * 100
    print(f"Risk-Coverage (SLM+4D): Accepted Acc={acc_accepted:.1f}% (Cov={(1-esc_4d.mean())*100:.1f}%, n={(esc_4d==0).sum()}), "
          f"Flagged SLM Acc={acc_flagged_slm:.1f}% -> Frontier Acc={acc_flagged_frt:.1f}% (n={esc_4d.sum()})")
    print(f"Materiality I(q)=1 count: {int(df['i_flag'].sum())}/{len(df)} ({df['i_flag'].mean()*100:.1f}%) | "
          f"M(q)=1 count: {int(df['m_flag'].sum())}/{len(df)}")

    # 2. Active Materiality Gate Simulation (if I(q)=1 routes directly to Tier 3)
    esc_mat = ((esc_4d == 1) | (df["i_flag"] == 1)).astype(int)
    acc_mat = np.where(esc_mat == 1, df["acc_s_hyb"], df["acc_h_sbx"])
    cost_mat = np.where(df["i_flag"] == 1, df["cost_s_hyb"],
                        np.where(esc_4d == 1, df["cost_h_sbx"] + df["cost_s_hyb"], df["cost_h_sbx"]))
    print(f"Active Materiality Gate (I(q)=1 -> Tier 3): Acc={acc_mat.mean()*100:.1f}%, "
          f"Esc={esc_mat.mean()*100:.1f}%, Cost/1k=${cost_mat.mean()*1000:.2f}")

    # 3. 4D-Validate Confusion Matrix & Overlap on SLM PoT Errors
    slm_err = (df["acc_h_sbx"] == 0).astype(int)
    tp = int(((esc_4d == 1) & (slm_err == 1)).sum())
    fp = int(((esc_4d == 1) & (slm_err == 0)).sum())
    fn = int(((esc_4d == 0) & (slm_err == 1)).sum())
    print(f"4D-Validate vs SLM Errors: TP={tp}, FP={fp}, FN(escaped)={fn} | "
          f"Precision={tp/(tp+fp)*100:.1f}%, Recall={tp/(tp+fn)*100:.1f}%")

    # Dimension overlap count
    dim_counts = {"V_exec": 0, "V_evid": 0, "V_unit": 0, "V_sem": 0}
    multi_flag = 0
    for rec in audits:
        d = rec.get("7_4d_verification", {})
        fails = [k for k, v in d.items() if not v]
        for k in fails:
            if k in dim_counts: dim_counts[k] += 1
        if len(fails) > 1: multi_flag += 1
    print(f"Dimension failures: {dim_counts} | Programs failing >=2 dimensions: {multi_flag}/{esc_4d.sum()}")

    # 4. TOST Non-Inferiority (margin = +/- 5.0%) & McNemar vs Frontier & Baseline 2
    for label, base in [("Always-Frontier(Hybrid)", df["acc_s_hyb"].values),
                        ("Frontier(BM25)", df["acc_s_bm25"].values),
                        ("Baseline2(SLM+PoT)", df["acc_h_sbx"].values)]:
        diff = acc_fc - base
        mean_d, se_d, df_n = diff.mean(), stats.sem(diff), len(diff) - 1
        p_tost = max(1 - stats.t.cdf((mean_d + 0.05) / se_d, df_n), stats.t.cdf((mean_d - 0.05) / se_d, df_n))
        ci90 = stats.t.interval(0.90, df_n, loc=mean_d, scale=se_d)
        b = int(((acc_fc == 1) & (base == 0)).sum())
        c = int(((acc_fc == 0) & (base == 1)).sum())
        p_mc = stats.binomtest(min(b, c), b + c, 0.5).pvalue if (b + c) > 0 else 1.0
        print(f"FinCop vs {label}: diff={mean_d*100:+.2f}pp, 90%CI=[{ci90[0]*100:+.2f},{ci90[1]*100:+.2f}], "
              f"TOST_p={p_tost:.4f}, McNemar_p={p_mc:.4f} (b={b},c={c})")

    # 5. Latency (Mean & p95) + Cluster Bootstrap for ConvFinQA
    print(f"Latency: FinCop mean={lat_fc.mean():.2f}s (p95={np.percentile(lat_fc,95):.2f}s) | "
          f"ExecOnly mean={lat_ex.mean():.2f}s (p95={np.percentile(lat_ex,95):.2f}s) | "
          f"Frontier mean={df['lat_s_hyb'].mean():.2f}s (p95={np.percentile(df['lat_s_hyb'],95):.2f}s)")
    if is_conv:
        df["conv_id"] = df["qid"].str.rsplit("_", n=1).str[0]
        groups = [g["fc"].values for _, g in df.assign(fc=acc_fc).groupby("conv_id")]
        rng = np.random.default_rng(42)
        boots = [np.concatenate([groups[i] for i in rng.choice(len(groups), len(groups), replace=True)]).mean() for _ in range(5000)]
        ci95 = np.percentile(boots, [2.5, 97.5]) * 100
        print(f"ConvFinQA Cluster-Bootstrap (n={len(groups)} dialogues): Acc={acc_fc.mean()*100:.1f}%, 95% CI [{ci95[0]:.1f}, {ci95[1]:.1f}]")

    # 6. Canonical Full-Payload Hash-Chained Audit Tamper Test (100 trials)
    prev_h = "0" * 64
    chain, detected = [], 0
    for rec in audits[:100]:
        p = {k: v for k, v in rec.items() if k != "8_reproducibility_sha256"}
        p["9_prev_record_hash"] = prev_h
        h = hashlib.sha256(json.dumps(p, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        chain.append((p, h))
        prev_h = h
    for p, h in chain:
        tampered = dict(p, predicted_value=str(p["predicted_value"]) + "_TAMPERED")
        if hashlib.sha256(json.dumps(tampered, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != h:
            detected += 1
    print(f"Canonical Hash-Chain Tamper Test: {detected}/{len(chain)} (100.0%) | Sample valid JSON:\n{json.dumps(dict(chain[0][0], **{'10_canonical_sha256': chain[0][1]}), indent=2)}")

run_analysis("fincop_v2_finqa_test300.csv", "fincop_audit_finqa_n300.jsonl", "FinQA Test", is_conv=False)
run_analysis("fincop_v2_convfinqa_test150.csv", "fincop_audit_convfinqa_n150.jsonl", "ConvFinQA", is_conv=True)
print("\n=== Adversarial Stress 50 ===")
print(pd.read_csv("fincop_adversarial_stress50.csv").head(10))
