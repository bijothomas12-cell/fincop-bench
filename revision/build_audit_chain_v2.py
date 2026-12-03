"""Rebuild the FinQA audit chain (policy 6b) in the v2 format from the logged CSV.

    python -I revision/build_audit_chain_v2.py [REPO_ROOT]

These records are generated post hoc from logged outputs, so they say so:
`generated_post_hoc` is true, `timestamp_utc` is null (no inference time was
logged), and `passage_sha256` is null (passage text was not logged). Decoding
temperature is recorded as null because no sampling parameters were sent (the
model default applied). A live deployment fills the timestamp and passage hashes
at inference time.

Set FINCOP_AUDIT_HMAC_KEY to sign records; otherwise they are unsigned and the
script says so.
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from fincop_audit import AuditChain, Generator, make_record, signer_from_env, verify_chain  # noqa: E402

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
OUT = ROOT / "revision" / "out"
OUT.mkdir(parents=True, exist_ok=True)

BOOL_PREFIXES = ("did ", "was ", "were ", "is ", "are ", "does ", "do ", "has ", "have ")

# Prompts exactly as sent by fincop_v2_benchmark.py (see revision/paper/appendix_prompts.tex)
POT_PROMPT = ("Write a concise Python snippet assigning the final numerical answer to `result` using ONLY numbers from the context.\n"
              "If the question asks for a percentage, express `result` as a decimal (e.g., 14.5% -> 0.145).\n"
              "Output ONLY valid Python inside ```python ... ```.\n\n"
              "Context:\n{context}\n\nQuestion: {question}")
DIRECT_PROMPT = "Context:\n{context}\n\nReturn ONLY the final answer (number or yes/no): {question}"

HAIKU, SONNET = "claude-haiku-5-5", "claude-sonnet-5-5"  # as called in the run scripts
GEN = {
    "T1_direct": Generator(HAIKU, "direct-v1", DIRECT_PROMPT, None, 150),
    "T2_accepted": Generator(HAIKU, "pot-v1", POT_PROMPT, None, 512),
    "T3": Generator(SONNET, "pot-v1", POT_PROMPT, None, 512),
}


def main():
    fq = pd.read_csv(ROOT / "fincop_v2_finqa_test300.csv", float_precision="round_trip")
    log, anchor = OUT / "fincop_audit_v2_finqa_n300.jsonl", OUT / "fincop_audit_v2_finqa_n300.anchor.json"
    if log.exists():
        log.unlink()
    signer = signer_from_env()
    chain = AuditChain(str(log), signer)
    for r in fq.itertuples():
        is_bool = str(r.question).strip().lower().startswith(BOOL_PREFIXES)
        if is_bool and r.i_flag == 0:
            tier, gen, prog, val, lits, status, raw = "T1_direct", GEN["T1_direct"], None, None, [], "ACCEPTED_AUTO", None
        elif r.pass_4d_h == 1:
            tier, gen = "T2_accepted", GEN["T2_accepted"]
            prog, val, lits, status, raw = r.code_h, json.loads(r.flags_h), json.loads(r.lits_h), "ACCEPTED_AUTO", float(r.pred_h_sbx)
        else:
            tier, gen = "T3_escalated", GEN["T3"]
            val = json.loads(r.flags_sh) if isinstance(r.flags_sh, str) else None
            prog = r.code_sh if isinstance(r.code_sh, str) else None
            lits = json.loads(r.lits_sh) if isinstance(r.lits_sh, str) else []
            status = "ESCALATED_ACCEPTED" if val and all(val.values()) else "ABSTAIN_HUMAN_REVIEW"
            raw = float(r.pred_s_hyb) if pd.notna(r.pred_s_hyb) else None
        body = make_record(query_id=r.qid, timestamp_utc=None, doc_indices=json.loads(r.top_doc_ids),
                           passages=None, literals=lits, regulatory_topic_flag=r.i_flag, generator=gen,
                           program=prog, validation=val, tier=tier, status=status, raw_value=raw,
                           display_value=None if raw is None else f"{raw:.6g}", generated_post_hoc=True)
        chain.append(body)
    a = chain.anchor(str(anchor))
    res = verify_chain(str(log), signer, str(anchor))
    print(f"wrote {a['records']} records, head {a['head_sha256']}, signing={signer.alg}; verify ok={res['ok']}")
    if signer.alg == "none":
        print("NOTE: records are unsigned. Set FINCOP_AUDIT_HMAC_KEY (or use Ed25519Signer) for tamper-evidence.")


if __name__ == "__main__":
    main()
