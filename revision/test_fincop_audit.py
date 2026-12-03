"""Tests for revision/fincop_audit.py.   python -I -m pytest revision/test_fincop_audit.py"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fincop_audit import (AuditChain, Generator, HmacSigner, _es_number, canonicalize,  # noqa: E402
                          make_record, verify_chain)


@pytest.mark.parametrize("x,expected", [
    (0, "0"), (-0.0, "0"), (1, "1"), (1.0, "1"), (-1.5, "-1.5"), (12.299999999999997, "12.299999999999997"),
    (1e21, "1e+21"), (1e20, "100000000000000000000"), (1e-6, "0.000001"), (1e-7, "1e-7"),
    (123456789012345680000.0, "123456789012345680000"), (5e-324, "5e-324"),
    (1.7976931348623157e308, "1.7976931348623157e+308"), (0.1, "0.1"), (333333333.3333332, "333333333.3333332"),
])
def test_es_number(x, expected):
    assert _es_number(x) == expected


def test_rfc8785_key_order_and_whitespace():
    # RFC 8785 s3.2.3: sort by UTF-16 code units
    obj = {"€": 1, "\r": 2, "דּ": 3, "1": 4, "\U0001f600": 5, "\u0080": 6, "ö": 7}
    out = canonicalize(obj).decode()
    keys = list(json.loads(out))
    assert keys == ["\r", "1", "\u0080", "ö", "€", "\U0001f600", "דּ"]
    assert " " not in out


def test_matches_reference_implementation_if_available():
    rfc8785 = pytest.importorskip("rfc8785")
    obj = {"b": [1.0, 2.5e-7, 1e21, "x "], "a": {"z": None, "y": True}, "10_x": 12.299999999999997, "1_y": -0.0}
    assert canonicalize(obj) == rfc8785.dumps(obj)


def _chain(tmp_path, signer):
    log = tmp_path / "log.jsonl"
    c = AuditChain(str(log), signer)
    g = Generator("m", "v1", "prompt {x}", 0.0, 512)
    for i in range(5):
        c.append(make_record(query_id=f"q{i}", timestamp_utc="2026-12-03T00:00:00Z", doc_indices=[i],
                             passages=[f"passage {i}"], literals=[1.5 * i], regulatory_topic_flag=0, generator=g,
                             program=f"result = {i}", validation={"V_exec": True}, tier="T2", status="ACCEPTED_AUTO",
                             raw_value=12.299999999999997))
    anchor = tmp_path / "anchor.json"
    c.anchor(str(anchor))
    return log, anchor


def test_clean_chain_verifies(tmp_path):
    s = HmacSigner(b"k")
    log, anchor = _chain(tmp_path, s)
    assert verify_chain(str(log), s, str(anchor))["ok"]


def test_raw_value_preserved(tmp_path):
    log, _ = _chain(tmp_path, HmacSigner(b"k"))
    assert json.loads(log.read_text().splitlines()[0])["outcome"]["raw_value"] == 12.299999999999997


def test_detects_edit(tmp_path):
    s = HmacSigner(b"k")
    log, anchor = _chain(tmp_path, s)
    lines = log.read_text().splitlines()
    lines[2] = lines[2].replace("result = 2", "result = 3")
    log.write_text("\n".join(lines) + "\n", newline="\n")
    assert not verify_chain(str(log), s, str(anchor))["ok"]


def test_detects_truncation_with_anchor(tmp_path):
    s = HmacSigner(b"k")
    log, anchor = _chain(tmp_path, s)
    log.write_text("\n".join(log.read_text().splitlines()[:3]) + "\n")
    assert verify_chain(str(log), s)["ok"]            # chain alone cannot see it
    assert not verify_chain(str(log), s, str(anchor))["ok"]  # the anchor can


def test_full_rewrite_needs_key(tmp_path):
    """An attacker who rebuilds the whole chain without the key is caught by signatures."""
    good, attacker = HmacSigner(b"secret"), HmacSigner(b"guess")
    log, _ = _chain(tmp_path, attacker)
    assert not verify_chain(str(log), good)["ok"]
