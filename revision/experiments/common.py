"""Shared configuration for new FinCop runs (revision experiments).

Fixes relative to the v2 run scripts:
  * no sampling parameters are sent: the Claude 5.5 models (and API versions from
    2026-10-21) reject temperature/top_p/top_k, so decoding is the model default and
    is recorded as such in the audit records (temperature = null);
  * input/output token counts are logged, not only cost;
  * model IDs and prices come from one place, and the logged rows record them;
  * every call can write a live v2 audit record (timestamp, prompt hash,
    decoding parameters, passage hashes).

Set model IDs and prices to the ones you will name in the paper:
    export FINCOP_SLM_MODEL=claude-haiku-...    FINCOP_SLM_PRICE=in,out   (USD per 1M tokens)
    export FINCOP_FRT_MODEL=claude-sonnet-...   FINCOP_FRT_PRICE=in,out
"""
from __future__ import annotations

import datetime as dt
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fincop_audit import Generator  # noqa: E402

TEMPERATURE = None  # not settable for these models; recorded as null (model default)

POT_PROMPT = ("Write a concise Python snippet assigning the final numerical answer to `result` using ONLY numbers from the context.\n"
              "If the question asks for a percentage, express `result` as a decimal (e.g., 14.5% -> 0.145).\n"
              "Output ONLY valid Python inside ```python ... ```.\n\n"
              "Context:\n{context}\n\nQuestion: {question}")
DIRECT_PROMPT = "Context:\n{context}\n\nReturn ONLY the final answer (number or yes/no): {question}"
CONFIDENCE_PROMPT = ("Context:\n{context}\n\nQuestion: {question}\n\nCandidate program:\n```python\n{program}\n```\n"
                     "Candidate answer: {answer}\n\n"
                     "How likely is the candidate answer to be exactly correct? Reply with ONLY a number between 0 and 1.")


@dataclass(frozen=True)
class Model:
    model_id: str
    price_in: float   # USD per 1M input tokens
    price_out: float  # USD per 1M output tokens

    def cost(self, tin, tout):
        return (tin * self.price_in + tout * self.price_out) / 1e6


def _model(env_id, env_price):
    mid = os.environ.get(env_id)
    price = os.environ.get(env_price)
    if not mid or not price:
        sys.exit(f"Set {env_id} and {env_price} (e.g. 'in,out' USD per 1M tokens) to the model and list price "
                 "you will report in the paper.")
    pin, pout = (float(x) for x in price.split(","))
    return Model(mid, pin, pout)


def models():
    return _model("FINCOP_SLM_MODEL", "FINCOP_SLM_PRICE"), _model("FINCOP_FRT_MODEL", "FINCOP_FRT_PRICE")


def client():
    """Anthropic client. Like the v2 run scripts, reads ANTHROPIC_API_KEY from the repository's .env
    (python-dotenv), which takes precedence over a stale value in the shell."""
    from anthropic import Anthropic
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)
    except ImportError:
        pass
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key.startswith("sk-ant-"):
        sys.exit(f"ANTHROPIC_API_KEY is missing or not an Anthropic key (length {len(key)}, "
                 "should start with 'sk-ant-'). Put it in .env as ANTHROPIC_API_KEY=sk-ant-... "
                 "or set it in this shell.")
    return Anthropic(api_key=key)


def utc_now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def call(cl, model: Model, prompt: str, max_tokens: int):
    """One deterministic call. Returns text, input tokens, output tokens, cost, latency, timestamp."""
    ts = utc_now()
    t0 = time.perf_counter()
    resp = cl.messages.create(model=model.model_id, max_tokens=max_tokens,
                              messages=[{"role": "user", "content": prompt}])
    lat = time.perf_counter() - t0
    text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
    tin, tout = resp.usage.input_tokens, resp.usage.output_tokens
    stop = getattr(resp, "stop_reason", None)
    blocks = ",".join(str(getattr(b, "type", "?")) for b in resp.content)
    if not text.strip():
        print(f"  WARNING: empty text from {model.model_id} (stop_reason={stop}, output_tokens={tout}, "
              f"blocks=[{blocks}]); raise max_tokens if stop_reason is max_tokens", file=sys.stderr)
    return dict(text=text, tokens_in=tin, tokens_out=tout, cost=model.cost(tin, tout), latency=lat,
                timestamp_utc=ts, model_id=model.model_id, stop_reason=stop, blocks=blocks)


def extract_program(text):
    m = re.search(r"```python\s*(.*?)\s*```", text, re.DOTALL)
    return m.group(1).strip() if m else None


def generator(model: Model, kind: str, max_tokens: int | None = None):
    tmpl, ver, mt = {"pot": (POT_PROMPT, "pot-v1", 512), "direct": (DIRECT_PROMPT, "direct-v1", 150)}[kind]
    return Generator(model.model_id, ver, tmpl, TEMPERATURE, max_tokens or mt)
