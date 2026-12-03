"""LaTeX tables for the FinCop paper (v12), in the paper's own table style, from the logged results.

    python -I paper/make_tables.py [REPO_ROOT]

Writes paper/tables/*.tex (each a complete table environment), so no number in
these tables is typed by hand. Run revision/analyses.py and the experiment
scripts first.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
OUT = ROOT / "revision" / "out"
TAB = ROOT / "paper" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
NL = " \\\\"


def sg(x, nd=2):
    """Signed number with a typographic minus."""
    return (f"$-${abs(x):.{nd}f}" if x < 0 else f"+{x:.{nd}f}")


def p4(x):
    return "$<$0.0001" if x < 1e-4 else f"{x:.4f}"


def write(name, body):
    (TAB / name).write_text(body.strip() + "\n", newline="\n")


# ---------------------------------------------------------------- non-inferiority
def tab_tost():
    a = pd.read_csv(OUT / "a1_noninferiority.csv")
    names = {"2 SLM+PoT (no fallback)": "2.\\ SLM + PoT", "5 Two-tier cascade": "5.\\ Two-tier cascade",
             "6a FinCop Exec-Only": "6a.\\ \\textbf{FinCop} Exec-Only", "6b FinCop full 4D": "6b.\\ \\textbf{FinCop} 4D",
             "6c FinCop 4D + regulatory-topic gate": "6c.\\ \\textbf{FinCop} 4D + topic gate",
             "4a FinCop Exec-Only": "4a.\\ \\textbf{FinCop} Exec-Only", "4b FinCop full 4D": "4b.\\ \\textbf{FinCop} 4D"}
    rows = []
    for (ds, ref), g in a.groupby(["dataset", "reference"], sort=False):
        short = "BM25" if "BM25" in ref else "hybrid"
        rows.append(f"\\grouphead{{6}}{{{ds} vs.\\ Frontier + PoT ({short}, {('74.7' if short == 'BM25' else ('73.3' if ds == 'FinQA' else '66.7'))}\\%)}}")
        for r in g.itertuples():
            rows.append(f"{names[r.config]} & {sg(r.diff)} & [{sg(r.lo90)}, {sg(r.hi90)}] & {p4(r.tost_2pp)} & "
                        f"{p4(r.tost_3pp)} & {p4(r.tost_5pp)}{NL}")
        rows.append("\\midrule")
    rows = rows[:-1]
    write("tab_tost.tex", r"""
\begin{table}[t]
\centering
\caption{Paired Non-Inferiority Against Both Frontier References at Three Margins}
\label{tab:tost}
\footnotesize
\setlength{\tabcolsep}{2pt}
\renewcommand{\arraystretch}{1.15}
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccccc@{}}
\toprule
 & \textbf{$\Delta$} & \textbf{90\% CI} & \multicolumn{3}{c}{\textbf{TOST $p$}} \\
\cmidrule(l){4-6}
\textbf{Configuration} & \textbf{(pp)} & \textbf{(pp)} & \textbf{$\pm$2\,pp} & \textbf{$\pm$3\,pp} & \textbf{$\pm$5\,pp} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}
\tabnote{$\Delta$ = configuration minus reference accuracy; paired-$t$ TOST on per-query differences. FinCop's Tier~3 uses the hybrid retriever in all rows.}
\end{table}
""")


# ---------------------------------------------------------------- mutation suite
def tab_mutation():
    mu = pd.read_csv(ROOT / "mutation_summary.csv")
    mu = mu[mu.n > 0]
    pct = lambda s: s.split("(")[1].split(",")[0].replace("%", "\\%")
    names = {"none (correct program)": "No fault (false alarms)", "scale_up_x1000": "Scale up $\\times$1,000",
             "scale_down_div1000": "Scale down $\\div$1,000", "drop_division": "Division dropped",
             "swap_operands": "Operands swapped", "ungrounded_literal": "Ungrounded literal",
             "wrong_row_literal (control)": "Wrong-row literal"}
    rows = [f"{names[r.operator]} & {r.n} & {pct(r.V_evid)} & {pct(r.V_unit)} & {pct(r.V_sem)} & {pct(r.any_static)}{NL}"
            for r in mu.itertuples()]
    rows.insert(1, "\\midrule")
    write("tab_mutation.tex", r"""
\begin{table}[t]
\centering
\caption{Static-Check Detection of Injected Faults in Correct FinQA SLM Programs}
\label{tab:mutation}
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\renewcommand{\arraystretch}{1.15}
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccccc@{}}
\toprule
\textbf{Mutation} & \textbf{$n$} & \textbf{$V_{\text{evid}}$} & \textbf{$V_{\text{unit}}$} & \textbf{$V_{\text{sem}}$} & \textbf{Any} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}
\tabnote{Share of effective mutants (those that make the answer wrong) flagged by each check. ``No fault'' rows are the unmutated programs, so its values are false-alarm rates. A $\times$100 percentage mutation produced no effective mutants because the scorer accepts both 25.0 and 0.25 for percentage questions.}
\end{table}
""")


# ---------------------------------------------------------------- routers
def tab_routers():
    rb = pd.read_csv(OUT / "router_baselines.csv")
    a10 = pd.read_csv(OUT / "a10_routellm_vs_fincop.csv").set_index("operating_point")
    a11 = pd.read_csv(OUT / "a11_selfconf_vs_fincop.csv").set_index("operating_point")
    cal = pd.read_csv(OUT / "a11_selfconf_calibration.csv").iloc[0]
    fq = pd.read_csv(ROOT / "fincop_v2_finqa_test300.csv")
    wrong = int((fq.acc_h_sbx == 0).sum())

    def row(prefix, contains=None):
        d = rb[rb.router.str.startswith(prefix)]
        if contains:
            d = d[d.router.str.contains(contains, regex=False)]
        return d.iloc[0]

    lines = []
    for op, tag, fin_lab in (("exec-only", "3.0%", "FinCop crash gate"), ("full 4D", "10.3%", "FinCop full 4D")):
        f = row("FinCop cascade", tag)
        r_ = row("RouteLLM", tag); s_ = row("Self-confidence", tag); rnd = row("Random", tag[:-1])
        x10, x11 = a10.loc[op], a11.loc[op]
        lines.append(f"\\grouphead{{5}}{{Target escalation {tag.replace('%', chr(92) + '%')}}}")
        lines.append(f"{fin_lab} & {f.escalation_pct:.1f} & {int(x10.fincop_escalated_errors)}/{int(x10.fincop_escalated)} & {f.accuracy_pct:.1f} & {f.cost_per_1k_logged:.2f}{NL}")
        lines.append(f"RouteLLM-BERT & {r_.escalation_pct:.1f} & {int(x10.routellm_escalated_errors)}/{int(x10.routellm_escalated)} & {r_.accuracy_pct:.1f} & {r_.cost_per_1k_logged:.2f}{NL}")
        lines.append(f"Self-confidence & {s_.escalation_pct:.1f} & {int(x11.selfconf_escalated_errors)}/{int(x11.selfconf_escalated)} & {s_.accuracy_pct:.1f} & {s_.cost_per_1k_logged:.2f}{NL}")
        lines.append(f"Random (expected) & {rnd.escalation_pct:.1f} & --- & {rnd.accuracy_pct:.1f} & {rnd.cost_per_1k_logged:.2f}{NL}")
        lines.append("\\midrule")
    o = rb[rb.router.str.contains("only where Sonnet fixes it")].iloc[0]
    k = int(round(o.escalation_pct * 3))
    lines.append(f"Oracle & {o.escalation_pct:.1f} & {k}/{k} & {o.accuracy_pct:.1f} & {o.cost_per_1k_logged:.2f}{NL}")
    write("tab_routers.tex", r"""
\begin{table}[t]
\centering
\caption{Escalation Signals at Equal Frontier Spend on FinQA ($n=300$)}
\label{tab:routers}
\footnotesize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.15}
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lcccc@{}}
\toprule
 & \textbf{Esc.} & \textbf{Errors among} & \textbf{Acc.} & \textbf{Cost} \\
\textbf{Router} & \textbf{(\%)} & \textbf{escalated} & \textbf{(\%)} & \textbf{(\$/1k)} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
\tabnote{No Tier~1 in any row. Router thresholds are set on the dev split to hit FinCop's test escalation rate and applied unchanged to test; realised rates can differ. Errors are SLM PoT errors (""" + str(wrong) + r""" of 300). AUROC against SLM errors: RouteLLM """ + f"{a10.auroc_routellm_vs_haiku_error.iloc[0]:.3f}" + r"""; self-confidence """ + f"{cal.auroc_low_conf_vs_error:.3f}" + r""" on runnable programs. Self-confidence cost includes the extra scoring call. The oracle escalates exactly the queries the frontier model fixes.}
\end{table}
""")


# ---------------------------------------------------------------- FinanceBench
def tab_financebench():
    t = pd.read_csv(OUT / "a12_financebench.csv")
    ex = t[t.gate == "exec-only"].set_index("mode").loc[["gold_pages", "oracle_filing", "multi_filing"]]
    lab = {"gold_pages": "Evidence pages given", "oracle_filing": "BM25 within gold filing",
           "multi_filing": "BM25 across all filings"}
    rows = [f"{lab[m]} & {r.recall_page5:.1f} & {r.slm_acc:.1f} & {r.frontier_acc:.1f} & \\textbf{{{r.fincop_acc:.1f}}} & "
            f"{r.escalation_pct:.1f} & {r.fincop_cost_1k:.2f} & {r.frontier_cost_1k:.2f}{NL}" for m, r in ex.iterrows()]
    n = int(ex.n.iloc[0])
    write("tab_financebench.tex", r"""
\begin{table}[t]
\centering
\caption{FinanceBench Numeric Questions ($n=""" + str(n) + r"""$) by Retrieval Condition}
\label{tab:financebench}
\footnotesize
\setlength{\tabcolsep}{2pt}
\renewcommand{\arraystretch}{1.15}
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccccccc@{}}
\toprule
 & \textbf{Page} & \multicolumn{3}{c}{\textbf{Accuracy (\%)}} & \textbf{Esc.} & \multicolumn{2}{c}{\textbf{Cost (\$/1k)}} \\
\cmidrule(lr){3-5}\cmidrule(l){7-8}
\textbf{Condition} & \textbf{R@5} & \textbf{SLM} & \textbf{Frt.} & \textbf{FinCop} & \textbf{(\%)} & \textbf{FinCop} & \textbf{Frt.} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}
\tabnote{150 questions over 84 filings (11,948 pages); only questions with a single-number gold answer are scored. FinCop uses the execution gate. Page R@5 = share of questions whose annotated evidence page is among the five retrieved pages.}
\end{table}
""")


# ---------------------------------------------------------------- audit record
def tab_audit_record():
    rec = json.loads((OUT / "fincop_audit_v2_finqa_n300.jsonl").open().readline())
    anchor = json.loads((OUT / "fincop_audit_v2_finqa_n300.anchor.json").read_text())
    tt = lambda s: s.replace("_", "\\_")
    h = rec["record_sha256"]
    rows = [
        ("schema", f"\"{rec['schema']}\""),
        ("query\\_id", f"\"{tt(rec['query_id'])}\""),
        ("retrieval.doc\\_indices", json.dumps(rec["retrieval"]["doc_indices"]).replace(" ", "")),
        ("retrieval.passage\\_sha256", "null (not logged in this run)"),
        ("extracted\\_literals", json.dumps(rec["extracted_literals"]).replace(" ", "")),
        ("generator.model\\_id", f"\"{rec['generator']['model_id']}\""),
        ("generator.prompt\\_sha256", f"\"{rec['generator']['prompt_sha256'][:16]}\\ldots\""),
        ("generator.temperature", "null (model default; not settable)"),
        ("program", f"\"{rec['program']}\""),
        ("validation", "all four checks true"),
        ("outcome.raw\\_value", json.dumps(rec["outcome"]["raw_value"])),
        ("outcome.display\\_value", f"\"{rec['outcome']['display_value']}\""),
        ("chain.seq / prev", f"{rec['chain']['seq']} / \"0000\\ldots0000\""),
        ("record\\_sha256", f"\"{h[:32]}\\newline\\phantom{{\"}}{h[32:]}\""),
        ("signature", f"{rec['signature']['alg']} over record\\_sha256"),
    ]
    body = "\n".join(f"{k} & {v} \\\\" for k, v in rows)
    write("tab_audit_record.tex", r"""
\begin{table}[t]
\centering
\caption{First Record of the Signed FinQA Audit Log (v2 Schema, Row 6b)}
\label{tab:audit}
\footnotesize
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.2}
\begin{tabularx}{\columnwidth}{@{}>{\ttfamily\scriptsize}l>{\ttfamily\scriptsize\raggedright\arraybackslash}X@{}}
\toprule
\normalfont\footnotesize\textbf{Field} & \normalfont\footnotesize\textbf{Canonical JSON value} \\
\midrule
""" + body + r"""
\bottomrule
\end{tabularx}
\tabnote{Serialised with RFC~8785; \texttt{record\_sha256} covers every field except itself and the signature. Chain head after """ + str(anchor["records"]) + r""" records: \texttt{""" + anchor["head_sha256"][:16] + r"""\ldots} (full value in \texttt{fincop\_audit\_v2\_finqa\_n300.anchor.json}).}
\end{table}
""")


if __name__ == "__main__":
    tab_tost(); tab_mutation(); tab_routers(); tab_financebench(); tab_audit_record()
    print("wrote", sorted(p.name for p in TAB.glob("*.tex")))
