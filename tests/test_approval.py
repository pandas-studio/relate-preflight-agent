"""Approval tokens (preflight/approval.py)."""

from __future__ import annotations

import base64
import json
import threading

import pytest

from preflight import approval
from preflight.approval import ApprovalError, NonceLedger, canonical, issue, verify

KEY = bytes(range(32))
CALL = {"tool": "fixture::archive", "args": {"item_id": "tmp-1"}, "table_digest": "d" * 64}


def token(**over):
    params = {**CALL, "graph_generation": 3, "now": 1000.0}
    params.update(over)
    return issue(KEY, **params)


def check(tok, **over):
    params = {**CALL, "now": 1001.0}
    params.update(over)
    return verify(KEY, tok, **params)


def code_of(fn):
    with pytest.raises(ApprovalError) as info:
        fn()
    return info.value.code


def test_canonical_is_order_free_and_typed():
    assert canonical({"b": 1, "a": "x"}) == b'{"a":"x","b":1}'
    assert canonical({"v": 1}) != canonical({"v": True})
    assert canonical({"v": "ü"}) == '{"v":"ü"}'.encode()
    with pytest.raises(ValueError):
        canonical({"v": float("nan")})


def test_roundtrip_payload():
    payload = check(token())
    assert payload["tool"] == "fixture::archive"
    assert payload["args"] == {"item_id": "tmp-1"}
    assert payload["graph_generation"] == 3
    assert payload["exp"] == 1010.0
    assert len(payload["nonce"]) == 32


def test_nonces_differ():
    assert check(token())["nonce"] != check(token())["nonce"]


def _flip_last(tok: str) -> str:
    return tok[:-1] + ("0" if tok[-1] != "0" else "1")


def _raw_signed(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode() + "." + approval._sign(KEY, raw)


def _nan_payload() -> bytes:
    p = {**CALL, "graph_generation": 1, "nonce": "a" * 32}
    return canonical(p)[:-1] + b',"exp":NaN}'


def _resign(tok: str, mutate) -> str:
    body, _ = tok.split(".")
    payload = json.loads(base64.urlsafe_b64decode(body))
    mutate(payload)
    raw = canonical(payload)
    return base64.urlsafe_b64encode(raw).decode() + "." + approval._sign(KEY, raw)


@pytest.mark.parametrize(
    ("make", "expected"),
    [
        (lambda: None, "TOKEN_INVALID"),
        (lambda: 5, "TOKEN_INVALID"),
        (lambda: "", "TOKEN_INVALID"),
        (lambda: "abc", "TOKEN_INVALID"),
        (lambda: "a.b.c", "TOKEN_INVALID"),
        (lambda: _flip_last(token()), "TOKEN_INVALID"),
        (lambda: token().replace(".", "!."), "TOKEN_INVALID"),
        (lambda: " " + token(), "TOKEN_INVALID"),
        (lambda: token().upper(), "TOKEN_INVALID"),
        (lambda: issue(bytes(32), **CALL, graph_generation=3, now=1000.0), "TOKEN_INVALID"),
        (lambda: _resign(token(), lambda p: p.pop("nonce")), "TOKEN_INVALID"),
        (lambda: _resign(token(), lambda p: p.update(extra=1)), "TOKEN_INVALID"),
        (lambda: _resign(token(), lambda p: p.update(exp=True)), "TOKEN_INVALID"),
        (lambda: _resign(token(), lambda p: p.update(nonce="X" * 32)), "TOKEN_INVALID"),
        (lambda: _resign(token(), lambda p: p.update(graph_generation=[])), "TOKEN_INVALID"),
        (lambda: _resign(token(), lambda p: p.update(graph_generation=True)), "TOKEN_INVALID"),
        (lambda: _resign(token(), lambda p: p.update(graph_generation=None)), "TOKEN_INVALID"),
        (lambda: token(graph_generation=None), "TOKEN_INVALID"),
        (lambda: _resign(token(), lambda p: p.update(args=["x"])), "TOKEN_INVALID"),
        (lambda: _raw_signed(b'{"args":{},"exp":NaN}'), "TOKEN_INVALID"),
        (lambda: _raw_signed(b"not json"), "TOKEN_INVALID"),
    ],
)
def test_malformed_or_forged(make, expected):
    assert code_of(lambda: check(make())) == expected


@pytest.mark.parametrize(
    "over",
    [
        {"tool": "fixture::purge"},
        {"args": {"item_id": "tmp-2"}},
        {"args": {"item_id": "tmp-1", "x": "y"}},
        {"args": {}},
        {"table_digest": "e" * 64},
    ],
)
def test_mismatch(over):
    assert code_of(lambda: check(token(), **over)) == "TOKEN_MISMATCH"


def test_argument_key_order_does_not_matter():
    tok = token(args={"a": "1", "b": "2"})
    assert check(tok, args={"b": "2", "a": "1"})["args"] == {"a": "1", "b": "2"}


def test_nan_expiry_never_verifies():
    assert code_of(lambda: check(_raw_signed(_nan_payload()))) == "TOKEN_INVALID"


def test_expiry_is_exclusive():
    tok = token()
    assert check(tok, now=1009.999)
    assert code_of(lambda: check(tok, now=1010.0)) == "TOKEN_EXPIRED"


def test_ledger_consumes_once_even_concurrently():
    ledger = NonceLedger()
    ledger.consume("a" * 32)
    assert code_of(lambda: ledger.consume("a" * 32)) == "TOKEN_REUSED"
    results = []
    barrier = threading.Barrier(8)

    def attempt():
        barrier.wait()
        try:
            ledger.consume("b" * 32)
            results.append("ok")
        except ApprovalError as exc:
            results.append(exc.code)

    threads = [threading.Thread(target=attempt) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == ["TOKEN_REUSED"] * 7 + ["ok"]


@pytest.mark.parametrize("value", ["zz", "00" * 31, ""])
def test_key_from_env_rejects(value):
    with pytest.raises(ValueError):
        approval.key_from_env(value)


def test_key_from_env_accepts_32_bytes():
    assert approval.key_from_env("ab" * 32) == bytes([0xAB]) * 32
