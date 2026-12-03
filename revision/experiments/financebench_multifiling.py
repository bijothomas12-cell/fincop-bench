"""FinCop on FinanceBench with multi-filing retrieval (reviewer item M5).

Unlike the FinQA/ConvFinQA runs, the candidate pool is EVERY page of EVERY
filing referenced in the open FinanceBench sample (about 80 10-K/10-Q/8-K PDFs),
so BM25 must find the right company, period and page. Retrieval can now fail,
which is the setting where routing signals such as U(q) might matter.

Data
  questions : Hugging Face  PatronusAI/financebench  (150-question open sample)
  filings   : https://github.com/patronus-ai/financebench  (pdfs/<doc_name>.pdf)
              git clone --depth 1 https://github.com/patronus-ai/financebench /tmp/financebench

Evaluation
  * Primary metric on numeric-answer questions (gold parses to one number),
    scored with the same 0.5% tolerance scorer as FinQA.
  * Non-numeric questions (free-text answers) are logged but not scored here;
    score them separately (human or LLM judge) and label them as such.
  * Configurations: SLM PoT, Frontier PoT, FinCop exec-only, FinCop full 4D,
    each with (a) multi-filing BM25 over all pages, (b) an oracle-filing
    filter (only pages of the gold doc) and (c) the annotated evidence pages
    given directly, to separate retrieval failure from reasoning failure.
  * Abstentions (a program that sets `result = None`) are counted per model,
    with how many of the small model's abstentions the gate escalated.

    pip install anthropic datasets rank_bm25 pypdf pandas scipy
    export ANTHROPIC_API_KEY=...  FINCOP_SLM_MODEL=...  FINCOP_SLM_PRICE=in,out  FINCOP_FRT_MODEL=...  FINCOP_FRT_PRICE=in,out
    python -I revision/experiments/financebench_multifiling.py --pdfs /tmp/financebench/pdfs [--limit 20] [--max-tokens 4096]

Check the Hugging Face column names against the dataset card before a full run;
the script stops with a clear message if an expected column is missing.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(REPO))
from common import POT_PROMPT, call, client, extract_program, generator, models, utc_now  # noqa: E402
from fincop_audit import AuditChain, make_record, signer_from_env  # noqa: E402
from mutation_test_4d import load_rules  # noqa: E402  (exact 4D rules from fincop_v2_benchmark.py)

TOP_K = 5
NEEDED = ("question", "answer", "doc_name", "evidence")


def load_questions():
    from datasets import load_dataset
    ds = load_dataset("PatronusAI/financebench", split="train").to_pandas()
    missing = [c for c in NEEDED if c not in ds.columns]
    if missing:
        sys.exit(f"FinanceBench columns changed; missing {missing}. Columns: {list(ds.columns)}")
    return ds


def parse_number(ans):
    """Gold answer -> single float, or None when the answer is not one number."""
    s = str(ans).replace(",", "").replace("$", "").strip()
    nums = re.findall(r"-?\(?\d+\.?\d*\)?", s)
    if len(nums) != 1 or len(s) > 40:
        return None
    v = float(nums[0].strip("()"))
    if nums[0].startswith("("):
        v = -v
    if "%" in s:
        v = v / 100.0
    return v


def load_pages(pdf_dir: Path, doc_names):
    from pypdf import PdfReader
    pages = []
    for doc in sorted(set(doc_names)):
        f = pdf_dir / f"{doc}.pdf"
        if not f.exists():
            print(f"  missing PDF: {f.name}")
            continue
        for i, p in enumerate(PdfReader(str(f)).pages):
            text = (p.extract_text() or "").strip()
            if text:
                pages.append({"doc": doc, "page": i, "text": f"[{doc} p.{i + 1}]\n{text}"})
    return pages


def _norm(t):
    return re.sub(r"[^a-z0-9]", "", str(t).lower())


def evidence_items(ev):
    if isinstance(ev, str):
        try:
            ev = json.loads(ev)
        except ValueError:
            return []
    return [dict(e) for e in (ev if isinstance(ev, (list, tuple, np.ndarray)) else [])]


def evidence_pages(ev, pages_by_doc):
    """Gold (doc, page) pairs, located by TEXT: the page of the evidence doc whose text contains a
    snippet of the evidence. This avoids guessing whether evidence_page_num is 0- or 1-based (pypdf
    is 0-based); the declared number is only a fallback. Returns pages and how each was found."""
    out, how = set(), []
    for e in evidence_items(ev):
        d = e.get("evidence_doc_name") or e.get("doc_name")
        p = e.get("evidence_page_num", e.get("page_number"))
        snip = _norm(e.get("evidence_text", ""))
        cands = pages_by_doc.get(d, {})
        found = []
        if len(snip) >= 40:
            for key in (snip[:80], snip[len(snip) // 2: len(snip) // 2 + 80]):
                found = [pg for pg, txt in cands.items() if key in txt]
                if found:
                    break
        if found:
            out.update((d, pg) for pg in found)
            p0 = int(p) if p is not None else None
            how.append("text" + ("=declared(0-based)" if p0 in found else "=declared+1(1-based)" if p0 is not None and p0 - 1 in found else ""))
        elif d is not None and p is not None:
            out.add((d, int(p))); how.append("declared-only")
        else:
            how.append("none")
    return out, how


def abstained(program):
    """The model declined to compute (e.g. `result = None` with a comment that the figures are missing)."""
    return isinstance(program, str) and re.search(r"^\s*result\s*=\s*None\s*$", program, re.M) is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdfs", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--modes", nargs="+", default=["multi_filing", "oracle_filing", "gold_pages"],
                    choices=["multi_filing", "oracle_filing", "gold_pages"],
                    help="multi_filing: BM25 over every page of every filing; oracle_filing: BM25 within the "
                         "gold filing; gold_pages: the annotated evidence pages given directly")
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="output budget per PoT call; the models reason before answering, and 512 was too small "
                         "for 5-page contexts (stop_reason=max_tokens with no code)")
    args = ap.parse_args()
    out = REPO / "revision" / "out" / "financebench"
    out.mkdir(parents=True, exist_ok=True)

    from rank_bm25 import BM25Okapi
    run_4d, score = load_rules(str(REPO / "fincop_v2_benchmark.py"))
    slm, frt = models()
    cl = client()
    qs = load_questions()
    if args.limit:
        qs = qs.head(args.limit)
    pages = load_pages(args.pdfs, qs.doc_name)
    print(f"{len(qs)} questions, {len(pages)} pages from {len({p['doc'] for p in pages})} filings")
    bm25 = BM25Okapi([p["text"].lower().split() for p in pages])
    docs = np.array([p["doc"] for p in pages])
    pages_by_doc = {}
    for p in pages:
        pages_by_doc.setdefault(p["doc"], {})[p["page"]] = _norm(p["text"])
    ev0 = evidence_items(qs.evidence.iloc[0])
    print("evidence fields:", sorted(ev0[0].keys()) if ev0 else "none")
    how_all = []
    chain = AuditChain(str(out / "audit_v2.jsonl"), signer_from_env())

    rows = []
    for qi, q in enumerate(qs.itertuples()):
        gold_num = parse_number(q.answer)
        gold_pages, how = evidence_pages(q.evidence, pages_by_doc)
        how_all += how
        scores = bm25.get_scores(q.question.lower().split())
        page_index = {(p["doc"], p["page"]): i for i, p in enumerate(pages)}
        for mode in args.modes:
            if mode == "gold_pages":
                # Evidence given directly (reasoning only): the annotated evidence pages, in page order
                idx = sorted(page_index[gp] for gp in gold_pages if gp in page_index)[:TOP_K]
                if not idx:
                    continue
            else:
                s = scores if mode == "multi_filing" else np.where(docs == q.doc_name, scores, -np.inf)
                idx = [int(i) for i in np.argsort(s)[::-1][:TOP_K] if np.isfinite(s[i])]
            ctx = "\n---\n".join(pages[i]["text"] for i in idx)
            hit_doc = any(pages[i]["doc"] == q.doc_name for i in idx)
            hit_page = any((pages[i]["doc"], pages[i]["page"]) in gold_pages for i in idx)
            res = {}
            for tag, m in (("h", slm), ("s", frt)):
                r = call(cl, m, POT_PROMPT.format(context=ctx, question=q.question), args.max_tokens)
                prog = extract_program(r["text"])
                val, flags, lits = (None, {"V_exec": False, "V_evid": False, "V_unit": False, "V_sem": False}, [])
                if prog:
                    val, flags, lits = run_4d(prog, ctx, q.question)
                acc = int(score(val, str(gold_num), q.question)) if (gold_num is not None and val is not None) else (0 if gold_num is not None else None)
                res[tag] = dict(r, program=prog, value=val, flags=flags, lits=lits, acc=acc)
            h, f = res["h"], res["s"]
            for gate in ("exec_only", "full_4d"):
                passed = h["flags"]["V_exec"] if gate == "exec_only" else all(h["flags"].values())
                use, tier = (h, "T2_accepted") if passed else (f, "T3_escalated")
                status = "ACCEPTED_AUTO" if passed else ("ESCALATED_ACCEPTED" if all(f["flags"].values()) else "ABSTAIN_HUMAN_REVIEW")
                chain.append(make_record(
                    query_id=f"financebench_{q.financebench_id if hasattr(q, 'financebench_id') else qi}|{mode}|{gate}",
                    timestamp_utc=use["timestamp_utc"], doc_indices=idx, passages=[pages[i]["text"] for i in idx],
                    literals=use["lits"], regulatory_topic_flag=0,
                    generator=generator(slm if use is h else frt, "pot", args.max_tokens), program=use["program"],
                    validation=use["flags"], tier=tier, status=status, raw_value=use["value"]))
            rows.append({
                "qid": getattr(q, "financebench_id", qi), "mode": mode, "doc": q.doc_name,
                "question_type": getattr(q, "question_type", None), "numeric": gold_num is not None,
                "gold": q.answer, "recall_doc@5": int(hit_doc), "recall_page@5": int(hit_page),
                **{f"{k}_{t}": res[t][k] for t in ("h", "s")
                   for k in ("acc", "value", "cost", "tokens_in", "tokens_out", "latency", "stop_reason")},
                "gold_pages": json.dumps(sorted(gold_pages)), "gold_page_source": ";".join(how),
                "flags_h": json.dumps(h["flags"]), "program_h": h["program"], "program_s": f["program"],
                "exec_only_h": int(h["flags"]["V_exec"]), "pass_4d_h": int(all(h["flags"].values())),
                "abstain_h": int(abstained(h["program"])), "abstain_s": int(abstained(f["program"])),
            })
        if (qi + 1) % 10 == 0:
            pd.DataFrame(rows).to_csv(out / "financebench_rows.csv", index=False, lineterminator="\n")
            print(f"  {qi + 1}/{len(qs)}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "financebench_rows.csv", index=False, lineterminator="\n")
    print("gold-page location:", pd.Series(how_all).value_counts().to_dict())
    for t in ("h", "s"):
        n_trunc = int((df[f"stop_reason_{t}"] == "max_tokens").sum())
        if n_trunc:
            print(f"WARNING: {n_trunc} {'Haiku' if t == 'h' else 'Sonnet'} calls hit max_tokens; raise --max-tokens")
    chain.anchor(str(out / "audit_v2.anchor.json"))

    summ = []
    for mode, g in df[df.numeric].groupby("mode"):
        e_x, e_4 = g.exec_only_h == 0, g.pass_4d_h == 0
        cfgs = {"SLM PoT": (g.acc_h, g.cost_h, 0.0), "Frontier PoT": (g.acc_s, g.cost_s, 1.0),
                "FinCop exec-only": (np.where(e_x, g.acc_s, g.acc_h), g.cost_h + np.where(e_x, g.cost_s, 0), e_x.mean()),
                "FinCop full 4D": (np.where(e_4, g.acc_s, g.acc_h), g.cost_h + np.where(e_4, g.cost_s, 0), e_4.mean())}
        for name, (a, c, esc) in cfgs.items():
            summ.append({"mode": mode, "config": name, "n": len(g), "acc_pct": np.mean(a) * 100,
                         "cost_per_1k": np.mean(c) * 1000, "escalation_pct": float(esc) * 100,
                         "recall_doc@5": g["recall_doc@5"].mean() * 100, "recall_page@5": g["recall_page@5"].mean() * 100,
                         "slm_abstained": int(g.abstain_h.sum()), "frontier_abstained": int(g.abstain_s.sum()),
                         "slm_abstentions_escalated": int((g.abstain_h.astype(bool) & e_x.values).sum())
                         if name.startswith("FinCop") else np.nan})
    pd.DataFrame(summ).to_csv(out / "financebench_summary.csv", index=False, lineterminator="\n")
    print(pd.DataFrame(summ).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
