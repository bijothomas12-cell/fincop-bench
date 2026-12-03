"""FinCop audit records, v2: canonical, chained, signed and anchored.

What changed from the v1 log (fincop_audit_chain_finqa_n300.jsonl)
  * Canonical form follows RFC 8785 (JSON Canonicalization Scheme): keys sorted
    by UTF-16 code units, no whitespace, numbers in ECMAScript shortest form.
    v1 used json.dumps(sort_keys=True), whose float format is Python-specific.
  * Field names are semantic and nested, so sort order no longer depends on a
    numeric prefix ("10_" sorting before "1_").
  * The program's raw output is stored exactly (e.g. 12.299999999999997);
    any rounded display value is stored separately and labelled.
  * Each retrieved passage is identified by the SHA-256 of its text, not only
    by an integer index into an unversioned store.
  * Generator provenance: model id, prompt version, prompt SHA-256, decoding
    parameters (temperature, max_tokens).
  * Every record digest is signed (HMAC-SHA256 with a key held outside the log,
    or Ed25519 if the `cryptography` package is installed). An unsigned hash
    chain can be rebuilt end to end by anyone with write access; signatures
    and an external anchor are what make it tamper-evident.
  * The chain head and record count are written to an anchor file meant to be
    copied to a write-once store (WORM bucket, transparency log or KMS-signed
    object). Verification against the anchor detects tail truncation.

Stdlib only, except optional Ed25519.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Iterable

SCHEMA_VERSION = "fincop-audit/2"
GENESIS = "0" * 64


# --------------------------------------------------------------- RFC 8785
def _es_number(x: float | int) -> str:
    """ECMAScript Number.prototype.toString for finite doubles (RFC 8785 s3.2.2.3)."""
    if isinstance(x, bool):
        raise TypeError("bool is not a number")
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("RFC 8785 forbids NaN and Infinity")
    if x == 0:
        return "0"
    sign = "-" if x < 0 else ""
    r = repr(abs(x))  # shortest round-trip digits
    if "e" in r or "E" in r:
        mant, exp = r.lower().split("e")
        exp = int(exp)
    else:
        mant, exp = r, 0
    if "." in mant:
        ip, fp = mant.split(".")
    else:
        ip, fp = mant, ""
    digits = (ip + fp).lstrip("0")
    # position of decimal point relative to the start of `digits`
    lead_zeros = len(ip + fp) - len((ip + fp).lstrip("0"))
    n = len(ip) + exp - lead_zeros
    digits = digits.rstrip("0") or "0"
    k = len(digits)
    if k <= n <= 21:
        out = digits + "0" * (n - k)
    elif 0 < n <= 21:
        out = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        out = "0." + "0" * (-n) + digits
    else:
        e = n - 1
        es = ("+" if e >= 0 else "-") + str(abs(e))
        out = digits[0] + ("." + digits[1:] if k > 1 else "") + "e" + es
    return sign + out


def _es_string(s: str) -> str:
    out = ['"']
    for ch in s:
        c = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\f":
            out.append("\\f")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif c < 0x20:
            out.append(f"\\u{c:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def canonicalize(obj: Any) -> bytes:
    """Serialise `obj` per RFC 8785 and return UTF-8 bytes."""
    def enc(o):
        if o is None:
            return "null"
        if o is True:
            return "true"
        if o is False:
            return "false"
        if isinstance(o, (int, float)):
            return _es_number(o)
        if isinstance(o, str):
            return _es_string(o)
        if isinstance(o, (list, tuple)):
            return "[" + ",".join(enc(v) for v in o) + "]"
        if isinstance(o, dict):
            for k in o:
                if not isinstance(k, str):
                    raise TypeError("object keys must be strings")
            keys = sorted(o, key=lambda k: k.encode("utf-16-be"))
            return "{" + ",".join(_es_string(k) + ":" + enc(o[k]) for k in keys) + "}"
        raise TypeError(f"cannot canonicalise {type(o).__name__}")
    return enc(obj).encode("utf-8")


def sha256_hex(b: bytes | str) -> str:
    return hashlib.sha256(b.encode("utf-8") if isinstance(b, str) else b).hexdigest()


# ---------------------------------------------------------------- signing
class Signer:
    alg = "none"

    def sign(self, digest_hex: str) -> str | None:
        return None

    def verify(self, digest_hex: str, sig: str | None) -> bool:
        return sig is None


class HmacSigner(Signer):
    """Symmetric signing. Keep the key in a KMS/HSM, never next to the log."""
    alg = "HMAC-SHA256"

    def __init__(self, key: bytes, key_id: str = "default"):
        self.key, self.key_id = key, key_id

    def sign(self, digest_hex):
        return hmac.new(self.key, digest_hex.encode(), hashlib.sha256).hexdigest()

    def verify(self, digest_hex, sig):
        return sig is not None and hmac.compare_digest(self.sign(digest_hex), sig)


class Ed25519Signer(Signer):
    """Asymmetric signing: auditors verify with the public key only."""
    alg = "Ed25519"

    def __init__(self, private_key=None, public_key=None, key_id: str = "default"):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        self.sk = private_key or (Ed25519PrivateKey.generate() if public_key is None else None)
        self.pk = public_key or self.sk.public_key()
        self.key_id = key_id

    def sign(self, digest_hex):
        return self.sk.sign(bytes.fromhex(digest_hex)).hex()

    def verify(self, digest_hex, sig):
        from cryptography.exceptions import InvalidSignature
        try:
            self.pk.verify(bytes.fromhex(sig), bytes.fromhex(digest_hex))
            return True
        except (InvalidSignature, ValueError, TypeError):
            return False


def signer_from_env() -> Signer:
    key = os.environ.get("FINCOP_AUDIT_HMAC_KEY")
    if key:
        return HmacSigner(key.encode(), os.environ.get("FINCOP_AUDIT_KEY_ID", "env"))
    return Signer()


# ----------------------------------------------------------------- records
@dataclass
class Generator:
    model_id: str
    prompt_version: str
    prompt_template: str
    temperature: float | None  # None = model default (not sent; newer models reject sampling parameters)
    max_tokens: int

    def as_dict(self):
        return {"model_id": self.model_id, "prompt_version": self.prompt_version,
                "prompt_sha256": sha256_hex(self.prompt_template),
                "temperature": self.temperature, "max_tokens": self.max_tokens}


def make_record(*, query_id: str, timestamp_utc: str | None, doc_indices: Iterable[int],
                passages: Iterable[str] | None, literals: Iterable[float], regulatory_topic_flag: int,
                generator: Generator | None, program: str | None, validation: dict | None,
                tier: str, status: str, raw_value: Any, display_value: str | None = None,
                generated_post_hoc: bool = False) -> dict:
    """Build the body of one record (everything except the chain fields)."""
    passages = list(passages) if passages is not None else None
    return {
        "schema": SCHEMA_VERSION,
        "query_id": query_id,
        "timestamp_utc": timestamp_utc,
        "generated_post_hoc": generated_post_hoc,
        "retrieval": {
            "doc_indices": [int(i) for i in doc_indices],
            "passage_sha256": [sha256_hex(p) for p in passages] if passages is not None else None,
        },
        "extracted_literals": [float(x) for x in literals],
        "regulatory_topic_flag": int(regulatory_topic_flag),
        "generator": generator.as_dict() if generator else None,
        "program": program,
        "validation": validation,
        "outcome": {"tier": tier, "status": status, "raw_value": raw_value, "display_value": display_value},
    }


class AuditChain:
    """Append-only, hash-chained, signed log with an external anchor."""

    def __init__(self, path: str, signer: Signer | None = None):
        self.path, self.signer = path, signer or Signer()
        self.prev, self.count = GENESIS, 0

    def append(self, body: dict) -> dict:
        rec = dict(body)
        rec["chain"] = {"seq": self.count, "prev_record_sha256": self.prev}
        digest = sha256_hex(canonicalize(rec))
        rec["record_sha256"] = digest
        rec["signature"] = {"alg": self.signer.alg, "key_id": getattr(self.signer, "key_id", None),
                            "value": self.signer.sign(digest)}
        with open(self.path, "ab") as fh:
            fh.write(canonicalize(rec) + b"\n")
        self.prev, self.count = digest, self.count + 1
        return rec

    def anchor(self, anchor_path: str) -> dict:
        """Write the head and count. Copy this file to a WORM store."""
        a = {"schema": SCHEMA_VERSION, "log": os.path.basename(self.path),
             "records": self.count, "head_sha256": self.prev}
        a["anchor_signature"] = {"alg": self.signer.alg, "value": self.signer.sign(sha256_hex(canonicalize(a)))}
        with open(anchor_path, "wb") as fh:
            fh.write(canonicalize(a) + b"\n")
        return a


def verify_chain(path: str, signer: Signer | None = None, anchor_path: str | None = None) -> dict:
    """Recompute every digest, link and signature; compare with the anchor."""
    signer = signer or Signer()
    prev, n, problems = GENESIS, 0, []
    with open(path, "rb") as fh:
        for line_no, line in enumerate(fh, 1):
            rec = json.loads(line)
            claimed, sig = rec.pop("record_sha256"), rec.pop("signature")
            if rec["chain"]["seq"] != n:
                problems.append(f"line {line_no}: seq {rec['chain']['seq']} != {n}")
            if rec["chain"]["prev_record_sha256"] != prev:
                problems.append(f"line {line_no}: broken link")
            digest = sha256_hex(canonicalize(rec))
            if digest != claimed:
                problems.append(f"line {line_no}: digest mismatch (record altered)")
            if signer.alg != "none" and not signer.verify(claimed, sig.get("value")):
                problems.append(f"line {line_no}: bad signature")
            prev, n = claimed, n + 1
    if anchor_path:
        with open(anchor_path) as fh:
            a = json.load(fh)
        if a["records"] != n or a["head_sha256"] != prev:
            problems.append(f"anchor mismatch: anchor has {a['records']} records/head {a['head_sha256'][:12]}, "
                            f"log has {n}/{prev[:12]} (truncation or rewrite)")
    return {"records": n, "head_sha256": prev, "ok": not problems, "problems": problems}
