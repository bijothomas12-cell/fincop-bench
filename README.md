# FinCop benchmark

Code, per-query logs and analysis for *FinCop: Cost-Efficient Financial RAG with Execution-Gated Escalation,
Structural Validation Guards and Hash-Chained Audit Records* (Thomas and Jo, Australian Catholic University).

Repository: <https://github.com/bijothomas12-cell/fincop-bench>

## Reproduce the paper's numbers (no API key needed)

```bash
pip install numpy pandas scipy scikit-learn
python reproduce_paper_tables.py .          # original tables and the v1 audit chain
python revision/analyses.py .               # revision analyses -> revision/out/
python revision/experiments/router_baselines.py .
python revision/make_paper_numbers.py . --schedule logged   # LaTeX macros -> revision/paper/numbers.tex
python -m pytest revision/test_fincop_audit.py
```

To preview the revised sections: `pdflatex revision/paper/preview.tex` from the repository root (run bibtex once).

## What is where

| Path | Contents |
| --- | --- |
| `fincop_v2_benchmark.py` | Original FinQA run (dev 100, test 300): retrieval, prompts, 4D-Validate, routing |
| `fincop_convfinqa_and_stress.py` | ConvFinQA run (150) and the adversarial suite (5 inputs × 10 calls) |
| `fincop_v2_*.csv` | Per-query logs used by every table |
| `mutation_test_4d.py`, `mutation_*.csv` | Fault-injection test of the static checks (needs Hugging Face to rebuild contexts) |
| `revision/analyses.py` | Non-inferiority at ±2/3/5 pp vs both frontier references, per-trap precision, per-tier breakdown, static-check ablation, gate coverage, costs under two price schedules |
| `revision/fincop_audit.py` | Audit records v2: RFC 8785 canonical JSON, raw outputs, passage hashes, HMAC/Ed25519 signatures, external anchor, verifier |
| `revision/experiments/` | New runs: FinanceBench multi-filing, router baselines (RouteLLM, self-confidence), V_evid ablation |
| `revision/paper/` | Revised abstract, contributions, sections, prompts appendix and references (LaTeX) |
| `revision/CORRECTIONS.md` | Differences between the submitted paper and this code, and decisions still open |

## New runs

New experiments send no sampling parameters (the Claude 5.5 models reject `temperature`, `top_p` and `top_k`), log
token counts and write live audit records. Set the models and prices you
will report:

```bash
export ANTHROPIC_API_KEY=...
export FINCOP_SLM_MODEL=... FINCOP_SLM_PRICE=in,out    # USD per 1M tokens
export FINCOP_FRT_MODEL=... FINCOP_FRT_PRICE=in,out
git clone --depth 1 https://github.com/patronus-ai/financebench /tmp/financebench
python revision/experiments/financebench_multifiling.py --pdfs /tmp/financebench/pdfs --limit 10   # smoke run first
```

## Notes on the logged run

- The v2 run scripts sent no sampling parameters (the models do not accept them), so decoding used the model
  default; they logged per-call cost, not token counts.
- Costs were logged at the rates hard-coded in the scripts. `revision/analyses.py` reports them as logged and rescaled.
- `fincop_audit_chain_finqa_n300.jsonl` and `revision/out/fincop_audit_v2_finqa_n300.jsonl` were generated after the
  run from the CSVs. They are not signed; sign with `FINCOP_AUDIT_HMAC_KEY=... python revision/build_audit_chain_v2.py .`
