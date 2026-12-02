import json
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score
from datasets import load_dataset

rng = np.random.default_rng(42)

df_dev = pd.read_csv("fincop_v2_dev.csv")
df_test = pd.read_csv("fincop_v2_finqa_test300.csv")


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


# 1. Inspect 4D Verification Failure Breakdown on FinQA Test (n=300)
flag_counts = {"V_exec": 0, "V_evid": 0, "V_unit": 0, "V_sem": 0}
caught_errors = {"V_exec": 0, "V_evid": 0, "V_unit": 0, "V_sem": 0}
for _, r in df_test.iterrows():
    fl = json.loads(r["flags_h"])
    for k in flag_counts:
        if not fl.get(k, False):
            flag_counts[k] += 1
            if r["acc_h_sbx"] == 0:
                caught_errors[k] += 1

print("=== 4D VERIFICATION DIAGNOSTICS ON HAIKU PROGRAMS (n=300) ===")
for k in flag_counts:
    prec = (caught_errors[k] / flag_counts[k] * 100) if flag_counts[k] else 0.0
    print(f"  {k:8s}: Flagged={flag_counts[k]:3d} | True SLM Errors Caught={caught_errors[k]:3d} ({prec:.1f}% error precision)")


# 2. Evaluate FinCop Policy (Boolean-Safe Tier 1 + 4D-Verify Tier 2 + Risk/Entropy Tier 3)
def eval_refined_fincop(df, tau_risk=0.75, use_4d=True):
    accs, costs, lats, escs, tiers = [], [], [], [], []
    gate_col = "pass_4d_h" if use_4d else "exec_only_h"
    for _, r in df.iterrows():
        q_low = str(r["question"]).strip().lower()
        is_bool = q_low.startswith(("did ", "was ", "were ", "is ", "are ", "does ", "do ", "has ", "have "))
        u_eff = min(1.0, r["ent"] + 0.25 * r["i_flag"])

        if is_bool and u_eff <= tau_risk and r["i_flag"] == 0:
            accs.append(r["acc_h_dir"]); costs.append(r["cost_h_dir"]); lats.append(r["lat_h_dir"]); escs.append(0); tiers.append("Tier1_BoolDirect")
        elif u_eff <= tau_risk:
            if r[gate_col] == 1:
                accs.append(r["acc_h_sbx"]); costs.append(r["cost_h_sbx"]); lats.append(r["lat_h_sbx"]); escs.append(0); tiers.append("Tier2_SLM_4D")
            else:
                accs.append(r["acc_s_hyb"]); costs.append(r["cost_h_sbx"] + r["cost_s_hyb"]); lats.append(r["lat_h_sbx"] + r["lat_s_hyb"]); escs.append(1); tiers.append("Tier3_Esc_4DFail")
        else:
            accs.append(r["acc_s_hyb"]); costs.append(r["cost_s_hyb"]); lats.append(r["lat_s_hyb"]); escs.append(1); tiers.append("Tier3_Esc_RiskEntropy")
    return np.array(accs), np.array(costs), np.array(lats), np.array(escs), tiers


# Tune tau_risk strictly on Dev split (n=100)
best_tau, best_util = 0.75, -1e9
for tau in [0.40, 0.55, 0.70, 0.80, 0.90, 1.00]:
    a, c, _, _, _ = eval_refined_fincop(df_dev, tau_risk=tau, use_4d=True)
    util = np.mean(a) - 3.0 * np.mean(c)
    if util > best_util:
        best_util, best_tau = util, tau

print(f"\n[DEV TUNING] Frozen optimal tau* = {best_tau}")

# Evaluate on Held-Out FinQA Test (n=300)
c2_acc = np.where(df_test["pass_4d_h"] == 1, df_test["acc_h_sbx"], df_test["acc_s_hyb"])
c2_cost = np.where(df_test["pass_4d_h"] == 1, df_test["cost_h_sbx"], df_test["cost_h_sbx"] + df_test["cost_s_hyb"])
c2_lat = np.where(df_test["pass_4d_h"] == 1, df_test["lat_h_sbx"], df_test["lat_h_sbx"] + df_test["lat_s_hyb"])
c2_esc = 1 - df_test["pass_4d_h"].values

f_exec_acc, f_exec_cost, f_exec_lat, f_exec_esc, _ = eval_refined_fincop(df_test, tau_risk=best_tau, use_4d=False)
fc_acc, fc_cost, fc_lat, fc_esc, fc_tiers = eval_refined_fincop(df_test, tau_risk=best_tau, use_4d=True)

tier_df = pd.DataFrame({"Tier": fc_tiers, "Acc": fc_acc, "Cost": fc_cost})
print("\n=== PER-TIER BREAKDOWN ON FINQA TEST (n=300) ===")
print(tier_df.groupby("Tier").agg(Count=("Acc", "count"), Acc_Pct=("Acc", lambda x: round(x.mean()*100, 1)), Cost_1k_USD=("Cost", lambda x: round(x.mean()*1000, 2))))

rows = []
configs = [
    ("1. Single-Tier Haiku Direct (BM25)", df_test["acc_h_dir"].values, df_test["cost_h_dir"].values, df_test["lat_h_dir"].values, np.zeros(len(df_test))),
    ("2. Single-Tier Haiku + 4D-Python (No Fallback)", df_test["acc_h_sbx"].values, df_test["cost_h_sbx"].values, df_test["lat_h_sbx"].values, np.zeros(len(df_test))),
    ("3. De-confounded Sonnet + 4D-Python (BM25)", df_test["acc_s_bm25"].values, df_test["cost_s_bm25"].values, df_test["lat_s_bm25"].values, np.ones(len(df_test))),
    ("4. Always-Frontier Sonnet + 4D-Python (Hybrid)", df_test["acc_s_hyb"].values, df_test["cost_s_hyb"].values, df_test["lat_s_hyb"].values, np.ones(len(df_test))),
    ("5. Two-Tier Cascade (Haiku+4D -> Sonnet+4D)", c2_acc, c2_cost, c2_lat, c2_esc),
    (f"6a. FinCop (Exec-Only Gate, tau={best_tau})", f_exec_acc, f_exec_cost, f_exec_lat, f_exec_esc),
    (f"6b. FinCop (Full 3-Tier + 4D-Verify, tau={best_tau})", fc_acc, fc_cost, fc_lat, fc_esc),
]
for name, acc, cost, lat, esc in configs:
    lo, hi = bootstrap_ci(acc)
    p_val = mcnemar_pvalue(acc, df_test["acc_s_hyb"].values)
    rows.append({
        "Architecture": name,
        "Acc_Pct": round(float(np.mean(acc)) * 100, 1),
        "CI_95": f"[{lo}, {hi}]",
        "McNemar_p": round(p_val, 3),
        "Cost_1k_USD": round(float(np.mean(cost)) * 1000, 2),
        "Lat_s": round(float(np.mean(lat)), 2),
        "Esc_Pct": round(float(np.mean(esc)) * 100, 1),
    })

print("\n=== REFINED RIGOROUS TABLE 1: FinQA TEST (n=300, seed=42) ===")
print(pd.DataFrame(rows).to_string(index=False))

# 3. Inspect ConvFinQA sample row format
ds_conv = load_dataset("ChanceFocus/flare-convfinqa", split="test")
print("\n=== CONVFINQA SAMPLE ROW KEYS & TEXT ===")
print("Keys:", list(ds_conv[0].keys()))
print("text:", repr(ds_conv[0]["text"][:200]))
print("query:", repr(ds_conv[0]["query"][:300]))
print("answer:", repr(ds_conv[0]["answer"]))
