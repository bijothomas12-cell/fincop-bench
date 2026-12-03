# FinCop Paper 8: corrections and decisions before resubmission

Everything in this file was found by running `reproduce_paper_tables.py` and the code in this
repository against the submitted PDF. Items marked **Decision** need the authors to choose.
Items marked **Fixed in revision/** have replacement text or code ready.

## A. Paper vs repository errata

| # | Paper says | Repository shows | Status |
| --- | --- | --- | --- |
| E1 | Models `claude-haiku-4-5-20251001` and `claude-sonnet-4-5-20250929`, priced at $1/$5 and $3/$15 per 1M tokens | Run scripts call `claude-haiku-5-5` and `claude-sonnet-5-5`, with costs logged at $0.10/$0.50 and $2/$10 | **Decided 3 Dec 2026: Haiku 5.5 / Sonnet 5.5.** Already set in `revised_front_matter.tex`; prices stated in the Models paragraph. |
| E2 | Costs: FinQA $21.79 (reference), $8.74 (6a), $10.19 (6b), $10.56 (6c); savings 53.2–59.9% | Logged: $14.53, $1.31, $2.49, $2.77; savings 82.9–91.0%. Rescaled to the paper's stated rates: $21.79, $8.93, $10.70, $10.99; savings 49.6–59.0%. The paper's FinQA cascade costs match neither schedule (ConvFinQA costs do match the rescaled schedule). | **Decided: logged prices.** `numbers.tex` is generated with `--schedule logged`; Table `a6_costs.tex` shows logged costs only. Delete every 4.5 price and cost from the paper. |
| E3 | Deterministic decoding (T = 0.0) | The v2 scripts send no `temperature`, and the Claude 5.5 models reject sampling parameters, so T = 0 was never possible; decoding used the model default. (Only the older `fincop_rigorous_eval.py`, for older models, set 0.0.) | **Fixed in revision/**: text says decoding is the non-settable model default; new scripts send no sampling parameters. Repeated runs are the way to measure variance. |
| E4 | Adversarial suite: "fifty distinct parameterised instances (10 scenarios × 5 traps)" | 5 hard-coded questions, each called 10 times (`cases = [...] * 10`) | **Fixed in revision/**: described as 5 fixed inputs × 10 calls; detection claims moved to the mutation suite. |
| E5 | Retrieval: BM25 over "linearised table rows and surrounding paragraphs of the target SEC filing" | BM25 over a pool of whole per-question excerpts (300 for FinQA, 150 for ConvFinQA); top-5 excerpts concatenated | **Fixed in revision/** (Datasets, Retrieval and Models). |
| E6 | ConvFinQA: "sequential turns from the public validation split", "dialogue-clustered" CIs | One final turn per conversation from the FLARE `test` split; bootstrap is unclustered | **Fixed in revision/**. The reported CIs also differ slightly ([57.3, 74.0] paper vs [58.7, 73.3] script). Use the script's. |
| E7 | Row 6c accuracy 73.7% (221/300), with a +1/−1 offset story | 74.0% (222/300) | **Fixed in revision/** (macros). Delete the offset sentence in V-C. |
| E8 | 6b vs reference: 90% CI [−1.87, +2.53], TOST p = 0.0001; Baseline 2 TOST p = 0.0012 | [−1.94, +2.60], p = 0.0004; Baseline 2 p = 0.0099 | **Fixed in revision/** (Table `a1_noninferiority.tex`). |
| E9 | Tier 3 uses BM25 retrieval (Fig. 1, Sec. V-A) | `reproduce_paper_tables.py` scores Tier 3 with the hybrid-retrieval frontier run (`acc_s_hyb`). With BM25 at Tier 3, 6b = 73.3% (220/300). | **Decided: change Fig. 1 to hybrid.** Keeps 73.7%. Edit Fig. 1's Tier 3 box to "Hybrid (BM25 + BGE-small) + Frontier PoT", and replace the "eliminating dense vector infrastructure in Tier 3" sentence in V-A with the Tier 3 retrieval block in `revised_sections.tex`. |
| E10 | V_sem checks matching subtrahend/divisor operands in growth expressions | Not implemented: V_sem only checks the operator is present | **Fixed in revision/** (implementation note; mutation suite shows 27.3% detection of swapped operands). |
| E11 | Regulatory list includes "credit allowance" | Code list is "allowance for credit" and also includes "provision" | **Fixed in revision/** (renamed gate section lists the code's terms). |
| E12 | Dev objective Acc(%) − 3.0·Cost($/1k), grid {0.20, …, 1.00} | `reproduce_paper_tables.py`: acc − 3·cost-per-query, grid {0.40, …, 1.00}; `fincop_v2_benchmark.py`: acc − 15·cost | **Resolved.** Keep the paper's stated objective and grid. On dev, τ = 1.0 has the highest accuracy (80.0%) and lowest cost ($2.71/1k), so it wins for any cost weight (`revision/out/a9_dev_tuning.csv`). The original run's script (acc − 15·cost, its own routing) also picked 1.0. Text: "Routing threshold" paragraph. |
| E13 | Audit: every inference emits an 11-field record with timestamp, prompt version and T | Released chain has 10 fields, built after the run from the CSVs; no timestamp, prompt or decoding fields. Table V's record and digest don't correspond to the released log. | **Fixed in revision/**: v2 schema and code; released log marked `generated_post_hoc`; Table V replaced. |
| E14 | "logged input/output token counts" | Only cost was logged per call, not token counts | **Fixed in revision/** for new runs (`experiments/common.py` logs both). Reword the old claim to "logged per-call cost". |
| E15 | Unnormalised percentages (25.0 vs 0.25) motivate V_unit | The scorer accepts both, so this error can't lower measured accuracy (mutation n = 0) | **Fixed in revision/** (one sentence in the mutation section). |

## B. Formatting and presentation (checklist item 12)

- Author block: add the † marker to the second author so the AI Factory affiliation is used, and check the second
  author's surname is complete ("Sheethu Jo").
- Sample sizes: say "450 benchmark queries (300 FinQA, 150 ConvFinQA), 50 adversarial calls (5 inputs × 10), and 100
  dev queries" once in Section IV, and use the same wording in the abstract and the audit section.
- Table IV heading: the "4D-VA L I D A T E" spacing comes from a small-caps or `\textsc` macro inside the caption. Replace with
  `4D-Validate` in plain text or `\texttt{4D-Validate}`.
- Remove "Materiality" from the title of Sec. III-A and from Table I's FinCop column ("Regulatory-topic routing").
- If the paper uses the `verbatim` prompts in the appendix, add `\usepackage[T1]{fontenc}` so backticks print as backticks.

## C. Still to run (need your machine or API key)

| Script | Needs | Fills |
| --- | --- | --- |
| `revision/experiments/v_evid_ablation.py` | Hugging Face access only | One sentence in the ablation paragraph |
| `revision/experiments/router_baselines.py --routellm` | `pip install routellm`; local model, no API key | Router subsection |
| `revision/experiments/router_baselines.py --selfconf` | API key, about 400 short Haiku calls | Router subsection |
| `revision/experiments/financebench_multifiling.py` | API key, FinanceBench PDFs; about 150 × 2 conditions × 2 models | FinanceBench subsection |
| `revision/build_audit_chain_v2.py` with `FINCOP_AUDIT_HMAC_KEY` set | Your signing key | Signed release log |
