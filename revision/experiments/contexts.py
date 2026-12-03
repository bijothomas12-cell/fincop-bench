"""Rebuild the exact retrieved contexts used in the v2 FinQA run (needs Hugging Face access).

Mirrors fincop_v2_benchmark.load_flare_split(): one RNG (seed 42) draws the dev
sample (100 from 'valid') first, then the test sample (300 from 'test'). Each
pooled corpus is that sample in draw order; a query's context is its logged
top_doc_ids joined with '\\n---\\n'. Order is checked against the CSV qids.
"""
import json
import re
import sys

import numpy as np


def finqa_contexts(df_dev, df_test):
    from datasets import load_dataset
    rng = np.random.default_rng(42)
    out = {}
    for split, n, prefix, df in (("valid", 100, "finqa_dev", df_dev), ("test", 300, "finqa_test", df_test)):
        ds = load_dataset("ChanceFocus/flare-finqa", split=split)
        idx = rng.choice(len(ds), size=min(n, len(ds)), replace=False)
        corpus, qids = [], []
        for new_i, orig_i in enumerate(idx):
            row = ds[int(orig_i)]
            raw = str(row.get("query", ""))
            corpus.append(re.sub(r"^Please answer the given financial question.*?\n", "", raw).strip())
            qids.append(f"{prefix}_{row.get('id', new_i)}")
        if df is not None:
            if qids != list(df.qid):
                sys.exit(f"{split}: rebuilt sample order does not match the CSV qids")
            out[split] = ["\n---\n".join(corpus[j] for j in json.loads(t)) for t in df.top_doc_ids]
        # the dev draw must happen even when df_dev is None, to keep the RNG aligned
    return out.get("valid"), out.get("test")
