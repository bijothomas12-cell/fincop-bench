"""Build paper/fincop_v13.tex (8-page IEEE version) from paper/fincop_v12.tex.

    python -I paper/build_v12.py . && python -I paper/build_v13.py .

v13 keeps every result and figure of v12 but fits the 8-page limit:
tables whose content is already shown by a figure or stated in the text are
removed (mutation, per-check, routers, FinanceBench, audit record), the prompt
appendix moves to the repository, and the limitations are condensed.
Every edit is an exact find-and-replace and fails loudly if v12 changes.
"""
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
P = ROOT / "paper"
src = (P / "fincop_v12.tex").read_text()


def rep(old, new, count=1):
    global src
    n = src.count(old)
    if n != count:
        raise SystemExit(f"expected {count} occurrence(s), found {n}: {old[:90]!r}")
    src = src.replace(old, new)


def drop_float(label):
    """Remove the table/figure environment that carries \\label{label}."""
    global src
    i = src.index("\\label{" + label + "}")
    env = "table" if src.rfind("\\begin{table", 0, i) > src.rfind("\\begin{figure", 0, i) else "figure"
    b = src.rfind("\\begin{" + env, 0, i)
    e = src.index("\n", src.index("\\end{" + env, i)) + 1
    # swallow the blank line after the float
    while e < len(src) and src[e] == "\n":
        e += 1
    src = src[:b] + src[e:]


# ------------------------------------------------------------------ header
rep("% v12: every number", "% v13 (8-page IEEE version of v12): every number")

# ------------------------------------------------------------------ tables shown by figures or text
for lab in ["tab:mutation", "tab:per_check", "tab:routers", "tab:financebench", "tab:audit"]:
    drop_float(lab)

rep(r"Table~\ref{tab:mutation} and Fig.~\ref{fig:mutation} therefore inject",
    r"Fig.~\ref{fig:mutation} therefore injects")
rep(r"Table~\ref{tab:routers} and Fig.~\ref{fig:routers} compare",
    r"Fig.~\ref{fig:routers} compares")
rep(r"(Table~\ref{tab:financebench}, Fig.~\ref{fig:financebench})",
    r"(Fig.~\ref{fig:financebench})")
rep(r"Table~\ref{tab:per_check} reports each static check on FinQA SLM programs that execute successfully ($n = 291$). No single check flags errors at a rate significantly above the $25.8\%$ base rate (all Fisher's exact $p \ge 0.13$); $V_{\text{unit}}$ and $V_{\text{sem}}$ reach $50\%$ precision but on only $4$ and $10$ programs.",
    r"On the $291$ FinQA SLM programs that execute, no single static check flags errors at a rate significantly above the $25.8\%$ base rate: $V_{\text{evid}}$ is right on $4$ of $12$ flags, $V_{\text{unit}}$ on $2$ of $4$ and $V_{\text{sem}}$ on $5$ of $10$ (Fisher's exact $p \ge 0.13$).")
rep(r"once data files are checked out byte-identically. Table~\ref{tab:audit} shows its first record.",
    r"once data files are checked out byte-identically. Its head after $300$ records is \texttt{102293461bb78e60\ldots}; the full value, the first record and the verification script are in the repository.")

# ------------------------------------------------------------------ condensed prose
def between(start, end, new):
    """Replace src from `start` (inclusive) up to `end` (exclusive); both must be unique."""
    global src
    for a in (start, end):
        if src.count(a) != 1:
            raise SystemExit(f"anchor not unique ({src.count(a)}): {a[:80]!r}")
    i, j = src.index(start), src.index(end)
    if j <= i:
        raise SystemExit(f"end before start: {start[:60]!r}")
    src = src[:i] + new + src[j:]


between("Since April 2026, US banking supervisors", "\\end{abstract}", r"""Since April 2026, US banking supervisors have left generative AI outside model risk guidance, so institutions must choose and justify their own controls, yet financial NLP work proposes controls for numerical question answering without measuring how well each works. We present \textbf{FinCop}, a multi-tier financial Retrieval-Augmented Generation (RAG) architecture in which a Small Language Model (SLM) writes Program-of-Thought (PoT) code, programs failing validation escalate to a frontier model, and every decision enters a \textbf{signed, hash-chained JSON audit log}. Validation (\texttt{4D-Validate}) combines a runtime check ($V_{\text{exec}}$) with three Abstract Syntax Tree (AST) checks for literal grounding ($V_{\text{evid}}$), unit scale ($V_{\text{unit}}$) and operation alignment ($V_{\text{sem}}$). With Claude Haiku~5.5 and Sonnet~5.5, FinCop is non-inferior to always-frontier inference on FinQA ($73.7\%$ vs.\ $73.3\%$, TOST $p=0.027$ at $\pm 3$\,pp) at \textbf{82.9\%--91.0\%} lower API cost, and comparable on ConvFinQA ($66.0\%$ vs.\ $66.7\%$). Runtime failures are always errors, and neither a chat-preference router (RouteLLM) nor the SLM's own confidence is a better escalation signal (AUROC $0.574$ and $0.508$). The static checks flag natural errors at chance ($31.8\%$ precision) yet catch $85\%$--$87\%$ of injected scale, missing-division and ungrounded-literal faults at a $6.9\%$ false-alarm rate, while missing wrong-row errors. On FinanceBench, FinCop matches the frontier model given the evidence pages ($85.2\%$ vs.\ $83.3\%$) at $81.5\%$ lower cost; with page-level BM25 the SLM declines to answer and the execution gate escalates every refusal.
""")

between("\\begin{enumerate}\n    \\item \\textbf{The Cost--Accuracy", "\\section{Related Work", r"""\begin{enumerate}
    \item \textbf{Cost vs.\ accuracy:} Running every query through a frontier model costs \$14.53--\$16.94 per 1,000 queries in our setting; an SLM with code execution costs about $18\times$ less (\$0.82--\$0.91/1k) but reaches only $29.0\%$ on FinQA when answering directly.
    \item \textbf{Execution is not correctness:} Program-of-Thought (PoT) prompting \cite{chen2023pot, gao2023pal} delegates arithmetic to Python, but a script that exits cleanly can still mix thousands with millions, return $25.0$ instead of $0.25$, hard-code a number absent from the filing, or read a plausible but wrong table row.
    \item \textbf{Controls without evidence:} On 17~April 2026 the US banking agencies replaced SR~11-7 with SR~26-2, which excludes generative and agentic AI from its scope and leaves each organisation's own risk management and governance to determine appropriate controls \cite{frb2026sr262}. Institutions must therefore select controls and defend them with evidence of how often each flags a real error, what it misses, what it costs and what record it leaves. In Australia, APRA's CPS~230 (in force since 1~July 2025) and CPS~234 cover the operational and information-security risk of such systems, and ASIC found licensees' AI governance at risk of lagging adoption \cite{apra_cps230, apra_cps234, asic_rep798}.
\end{enumerate}

\textbf{The gap.} Recent systems propose such controls---budget-tiered verifiers \cite{jenq2026budgetverify}, contract-governed execution with abstention \cite{ko2026verifiquant}, small-model multi-agent pipelines \cite{liu2025finman}, human deferral in cascades \cite{fanconi2025cascaded} and lifecycle audit trails \cite{ojewale2026audittrails}---but, to our knowledge, none evaluates each control \emph{as a control}: its precision against the base error rate, its recall on known error types, its cost and its residual risk, together with cost routing and a tamper-evident record of every decision (Table~\ref{tab:novelty_comparison}).

We present \textbf{FinCop}, a multi-tier financial RAG framework coupling SLM execution with \texttt{4D-Validate}, an optional regulatory-topic gate and a signed, hash-chained audit log, and use it to audit which controls work. Our contributions are:
\begin{itemize}
    \item \textbf{A control-effectiveness audit} of runtime ($V_{\text{exec}}$), grounding ($V_{\text{evid}}$), unit-scale ($V_{\text{unit}}$) and operator-alignment ($V_{\text{sem}}$) checks on natural errors, a five-trap adversarial suite and $1{,}197$ fault-injected programs.
    \item \textbf{Escalation signals at equal spend:} random, oracle, RouteLLM and FrugalGPT-style self-confidence routing replayed at FinCop's escalation rates.
    \item \textbf{Statistical and retrieval-stress evaluation:} dev-frozen thresholds, paired TOST at $\pm 2$, $\pm 3$ and $\pm 5$\,pp, McNemar's tests, ablations, and FinanceBench under three retrieval conditions.
    \item \textbf{A tamper-evident audit record:} canonical (RFC~8785) JSON per decision with hash chaining, signatures and an external anchor, tested against the attacks each layer detects.
\end{itemize}

""")

between("% v11: related work expanded", "\\begin{table*}[t]\n\\centering\n\\caption{Gap Matrix", r"""\textbf{Routing and cascades.} Sequential cascades \cite{chen2023frugalgpt} and preference-trained routers \cite{ong2024routellm} send easy queries to cheaper models. In financial QA, FinMAN lets small models solve numerical questions through formula-selection, extraction and calculation agents with lightweight verification \cite{liu2025finman}, and BudgetVerify routes each FinQA answer to one of three verification tiers using a classifier trained on correctness and token cost \cite{jenq2026budgetverify}. Neither reports how often a verifier's flags are real errors, nor provides abstention or decision records.

\textbf{Verification and governed execution.} PoT \cite{chen2023pot} and PAL \cite{gao2023pal} delegate arithmetic to an interpreter, and LEVER reranks programs using execution results \cite{ni2023lever}. VerifiQuant wraps financial formulas in contracts with applicability, input, boundary and ambiguity gates, abstains when a numeric answer is unjustified and logs a diagnostic report per query \cite{ko2026verifiquant}; it reports no token cost, does not route between models and makes no compliance claim. Our static checks are lighter versions of such gates; we measure whether they work on natural errors.

\textbf{Deferral, audit and benchmarks.} Cascades that defer to a human expert have been studied for general and medical QA \cite{fanconi2025cascaded}, and lifecycle audit trails link model provenance to governance records \cite{ojewale2026audittrails}; neither covers per-calculation records in financial QA. FinQA \cite{chen2021finqa}, ConvFinQA \cite{chen2022convfinqa}, TAT-QA \cite{zhu2021tatqa} and FinanceBench \cite{islam2023financebench} expose the fragility of table-and-text numerical reasoning, and query performance prediction uses retrieval score dispersion to estimate difficulty \cite{shtok2012qpp}. As Table~\ref{tab:novelty_comparison} shows, FinCop is the only system we found that combines cost routing with per-control effectiveness, human deferral and per-decision audit records.

""")

between("\\tabnote{$\\checkmark$ = covered;", "\\end{table*}\n\n\\section{The FinCop Architecture}",
        r"""\tabnote{$\checkmark$ covered; $\circ$ partly covered; $\times$ not covered. FinCop's FinQA records are reconstructed post hoc and its FinanceBench records written at inference time (Section~\ref{sec:audit_trail}); its controls are framed against SR~26-2 but not validated by practitioners.}
""")

rep(r"""We avoid calling this \emph{materiality}: in accounting and audit practice, materiality is a judgement about the size of a misstatement, not the topic of a question, and a magnitude-based trigger is left to future work; and""",
    r"""(we avoid the term \emph{materiality}, which in audit practice concerns the size of a misstatement, not a question's topic); and""")

between("\\caption{End-to-end FinCop three-tier routing", "\\label{fig:architecture}", r"""\caption{FinCop routing. In Active Mode, regulatory-topic queries ($I(q)=1$) go directly to Tier~3; otherwise yes/no questions ($M(q)=0$) go to Tier~1 and the rest to Tier~2 (SLM PoT). Programs failing \texttt{4D-Validate} escalate to Tier~3; if Tier~3 also fails, the output carries an \texttt{ABSTAIN\_HUMAN\_REVIEW} status.}
""")

between("maximizing mean accuracy minus $3.0\\times$", "\n    \\item \\textbf{ConvFinQA ($n = 150$) \\cite", r"""maximizing accuracy minus $3.0\times$ mean cost per query (USD), and freeze $\tau^* = 1.0$---the highest dev accuracy ($80.0\%$) and lowest cost of the grid---before evaluating once on the $300$ test queries.""")

between("We evaluate eight configurations: (1)", "\n\nWe adopt a $\\pm 5.0$", r"""Table~\ref{tab:main_results} lists the eight configurations evaluated.""")

between("    \\item \\textbf{FinQA ($n = 300$):} Direct SLM inference fails", "\\end{itemize}\n\nFig.~\\ref{fig:cost_accuracy}", r"""    \item \textbf{FinQA ($n = 300$):} Direct SLM inference fails ($29.0\%$). FinCop solves $221/300$ ($73.7\%$, $95\%$ CI $[68.7, 78.7]$) vs.\ $220/300$ ($73.3\%$) for both Always-Frontier and the two-tier cascade; the extra query comes from Tier~1 on the $2$ yes/no questions. The paired difference against Always-Frontier is $+0.33$\,pp ($90\%$ CI $[-1.94, +2.60]$; TOST $p = 0.0004$ at $\pm 5$\,pp; McNemar's $p = 1.000$). The \emph{Exec-Only Gate} cuts cost by \textbf{91.0\%} (\$1.31 vs.\ \$14.53/1k) and full \texttt{4D-Validate} by \textbf{82.9\%} (\$2.49/1k). Baseline~2 (\texttt{SLM+PoT}, $72.0\%$, \$0.82/1k) is also non-inferior at $\pm 5$\,pp (TOST $p = 0.0099$), and FinCop's gain over it is not significant (Exec-Only $5$ vs.\ $0$ paired wins, $p = 0.063$; 4D $6$ vs.\ $1$, $p = 0.125$); FinCop's value lies in recovering runtime failures and emitting an auditable decision trail.
    \item \textbf{ConvFinQA ($n = 150$):} All queries went through Tier~2, so FinCop is the two-tier cascade here. It reaches $66.0\%$ ($99/150$) vs.\ $66.7\%$ for Always-Frontier (McNemar's $p = 1.000$) at \textbf{84.3\%} (Exec-Only, \$2.66/1k) and \textbf{74.0\%} (4D, \$4.40/1k) lower cost. The $90\%$ CI lower bounds ($-5.49$ and $-5.23$\,pp) fall just outside $-5$\,pp (TOST $p = 0.070$ and $0.059$), so we do not claim non-inferiority. Over Baseline~2 ($62.0\%$) the Exec-Only gate gains $+4.0$\,pp ($6$ vs.\ $0$, $p = 0.031$); the 4D gain is not significant ($7$ vs.\ $1$, $p = 0.070$).
    \item \textbf{Latency and Tier~3 retrieval:} Escalation adds $+0.55$\,s mean latency on FinQA ($1.96$\,s mean / $4.08$\,s $p_{95}$ vs.\ $1.41$ / $2.23$\,s), suitable for asynchronous compliance work rather than trading. Frontier + BM25 ($74.7\%$) and Frontier + Hybrid ($73.3\%$) do not differ (McNemar's $p = 0.344$) when BM25 Recall@5 is already $96.0\%$--$99.3\%$.
""")

between("Table~\\ref{tab:4d_ablation} disaggregates", "\n\n\\begin{table}[t]\n\\centering\n\\caption{Per-Trap", r"""Table~\ref{tab:4d_ablation} separates runtime failures ($V_{\text{exec}}=0$) from silent static flags ($V_{\text{exec}}=1$ but failing $V_{\text{evid}}$, $V_{\text{unit}}$ or $V_{\text{sem}}$). Runtime failures are always errors ($0/9$ and $0/14$ correct); escalating them yields $4$ of the $5$ queries the Exec-Only gate gains over Baseline~2 on FinQA (the fifth comes from Tier~1). The static checks, by contrast, flag natural errors at chance: $22$ FinQA programs ($7$ errors, $31.8\%$ precision; SLM accuracy $68.2\%$ vs.\ $74.7\%$ accepted, Fisher's $p = 0.460$) and $16$ ConvFinQA programs ($5$ errors; $68.8\%$ vs.\ $68.3\%$, $p = 1.000$), close to the base error rates of runnable programs ($25.8\%$ and $31.6\%$). Escalated, Sonnet~5.5 solves $15$ of the $22$ FinQA flags---exactly as many as the SLM had right---so static escalation adds \$1.18/1k without gaining accuracy.""")

rep(r"""where the SLM's response fails $V_{\text{exec}}$, either because no executable code block is returned or because the program fails at runtime (the run logs record only the pass/fail flag).""",
    r"""where the SLM's response fails $V_{\text{exec}}$.""")
between("The static checks behave differently.", "\n\nOn the small subset of FinQA", r"""The static checks behave differently: the SLM answers every Trap~0 and Trap~3 call correctly, yet \texttt{4D-Validate} flags $10/10$ and $9/10$ of them. Per-check flags were not logged here, but a conversion constant such as $1{,}000$ is neither exempt nor present in the context, so $V_{\text{evid}}$ would treat it as ungrounded, and $V_{\text{unit}}$ would fire when the question names no unit. All $20$ static-only flags fall on correct answers. The static checks thus act as a \emph{conservative review policy} that sends explicit scale conversions to a second reviewer, at a $54.0\%$ vs.\ $14.0\%$ flag rate; we do not claim they improve accuracy.""")
rep(r"""($I(q)=1$, $n=6/300$; $9$ with an expanded list adding terms such as \emph{gearing, CET1, going concern} and \emph{write-down})""",
    r"""($I(q)=1$, $n=6/300$)""")

between("Recomputing $V_{\\text{unit}}$ and $V_{\\text{sem}}$ from the logged", "\\subsection{Alternative Escalation Signals}", r"""Removing any single check, moving the percentage cap between $2$ and $100$, or sweeping $45$ $V_{\text{evid}}$ settings (threshold $0.5$--$1.0$, tolerance $0.1\%$--$1\%$, three exempt-constant sets) on rebuilt contexts leaves accuracy at $73.7\%$, and static-flag precision never exceeds $50\%$.

When the Tier~3 program also fails validation, FinCop emits \texttt{ABSTAIN\_HUMAN\_REVIEW}. Under full \texttt{4D-Validate}, $20$ of $31$ FinQA escalations ($6.7\%$ of queries) abstain, although the frontier answer is correct in $13$ of them; under Exec-Only, $4$ of $9$ abstain ($1.3\%$). At $m$ minutes of review per item, full \texttt{4D-Validate} implies about $1.1m$ analyst-hours per $1{,}000$ queries, excluded from Table~\ref{tab:main_results}.

""")

between("Fig.~\\ref{fig:routers} compares FinCop's gates", "\n\n\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\columnwidth]{figures/fig_routers.pdf}", r"""Fig.~\ref{fig:routers} compares FinCop's gates with other escalation signals at the same frontier spend (no Tier~1; thresholds set on dev to match FinCop's escalation rate). Random escalation would reach $72.0\%$ and $72.1\%$ in expectation, against $73.3\%$ for FinCop. RouteLLM's BERT router \cite{ong2024routellm}, trained on Chatbot Arena preferences, barely predicts SLM errors (AUROC $0.574$): at the lower operating point it escalated $7$ queries, $4$ of them errors, where FinCop's crash gate escalated $9$, all errors. A FrugalGPT-style scorer \cite{chen2023frugalgpt}, in which the SLM rates its own answer, carries no information on runnable programs (AUROC $0.508$) and is underconfident ($63\%$ stated vs.\ $74\%$ actual; ECE $0.16$). No paired difference from FinCop is significant (McNemar's $p \ge 0.73$), but neither signal beats a program crash, and self-confidence adds a model call per query. An oracle that escalates only queries the frontier fixes reaches $76.3\%$ at $4.3\%$ escalation, bounding the headroom at about $3$\,pp.""")

between("When the evidence is missing, the SLM usually declines", "\n\n\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\columnwidth]{figures/fig_financebench.pdf}", r"""Without the evidence, the SLM usually declines to compute: its program sets \texttt{result = None} and notes that the figures are absent ($50$ of $53$ unretrieved questions across filings and $34$ of $51$ within the gold filing; never when the page was retrieved). Such a program fails $V_{\text{exec}}$, and FinCop escalated every refusal, so the execution gate catches honest refusals as well as crashes. The frontier model declined only $9$ times and answered $9$ of $42$ questions correctly without retrieving the gold filing, presumably from other filings' comparatives or prior knowledge of these public documents. With $54$ scored questions these results are indicative.""")

between("A hash chain alone shows that a record was altered", "\n\n\\begin{table}[t]\n\\centering\n\\caption{Attacks Detected", r"""A hash chain alone convinces only someone who already holds a trusted copy: anyone with write access can rewrite a record and recompute later digests, or truncate the log. Table~\ref{tab:audit_layers} shows what signatures and an external anchor add; the released tests exercise each case. Publishing the chain head here makes this paper an external anchor for the released log, and Ed25519 signing lets auditors verify without the secret key.""")

between("We highlight seven methodological limitations", "\\section{Conclusion}", r"""(1)~\textbf{Same-unit row selection:} $68$ SLM errors escaped \texttt{4D-Validate} on FinQA; of $30$ sampled, $16$ chose a plausible wrong row or year with identical units, $9$ omitted a formula step and $5$ involved exempt constants or tolerance limits. The mutation suite confirms the checks cannot see wrong-row faults; a table-header verifier is the next step. (2)~\textbf{Retrieval:} FinQA and ConvFinQA pools make retrieval near-trivial, whereas page-level BM25 on FinanceBench largely fails ($1.9\%$ evidence-page recall across filings), so open-corpus savings need a stronger retriever; ConvFinQA prompts also include gold prior turns. (3)~\textbf{Single run:} each configuration ran once and temperature cannot be set, so run-to-run variance is unmeasured and one- or two-query differences should not be interpreted. (4)~\textbf{Audit provenance:} the FinQA log is reconstructed post hoc without timestamps or passage hashes; production use needs KMS or HSM key management and a write-once anchor. (5)~\textbf{Memorisation:} the frontier model answered some FinanceBench questions without the gold filing. (6)~\textbf{Scope:} one vendor's models, a five-case author-built adversarial suite, and a hand-curated topic lexicon that fires on $6/300$ FinQA queries. (7)~\textbf{Pricing:} costs use synchronous rates; batch endpoints would halve them while preserving the relative savings.

""")

# ------------------------------------------------------------------ TOST table: hybrid reference only (BM25 results stay in the text)
between("\\grouphead{6}{FinQA vs.\\ Frontier + PoT (BM25", "\\grouphead{6}{FinQA vs.\\ Frontier + PoT (hybrid", "")
rep(r"\caption{Paired Non-Inferiority Against Both Frontier References at Three Margins}",
    r"\caption{Paired Non-Inferiority Against Always-Frontier (Hybrid) at Three Margins}")
rep("\\label{tab:tost}\n\\footnotesize\n\\setlength{\\tabcolsep}{2pt}", "\\label{tab:tost}\n\\footnotesize\n\\setlength{\\tabcolsep}{1.5pt}")
rep(r"FinCop's Tier~3 uses the hybrid retriever in all rows.}",
    r"FinCop's Tier~3 uses the hybrid retriever in all rows. Against Frontier + BM25 (74.7\%), full \texttt{4D-Validate} has TOST $p = 0.049$ at $\pm$3\,pp and $0.203$ at $\pm$2\,pp.}")

# ------------------------------------------------------------------ prompt appendix -> repository
a = src.index("\\appendices")
b = src.index("\\bibliographystyle")
src = src[:a] + src[b:]
rep(r"Code, run logs, the adversarial", r"Code, prompts, run logs, the adversarial")

out = P / "fincop_v13.tex"
out.write_text(src)
print(f"wrote {out} ({src.count(chr(10))} lines)")
