"""One-use approval tokens: the gate signs one exact (tool, arguments) pair; the server checks it.

A token is ``<base64url(payload)>.<hex HMAC-SHA256(key, payload)>`` where the
payload is ``canonical()`` of::

    {"tool": "fixture::archive", "args": {...}, "table_digest": ..., "graph_generation": ...,
     "nonce": <32 hex>, "exp": <unix seconds>}

The demo process creates a fresh key per run and hands it to the fixture
server through the environment. The token travels in the MCP request's
``_meta`` under ``META_KEY``, never in the tool arguments, so the model never
sees it and the tool schemas stay clean.

``verify`` checks, in order: well-formed and signed (``TOKEN_INVALID``), the
same tool, the same arguments byte for byte after ``canonical()``, and the same
table digest (``TOKEN_MISMATCH``), not expired (``TOKEN_EXPIRED``). The caller
then consumes the nonce in a ``NonceLedger`` (``TOKEN_REUSED``) right before it
acts.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import math
import re
import secrets
import threading
import time

META_KEY = "preflight/approval"
KEY_ENV = "PREFLIGHT_APPROVAL_KEY"
MIN_KEY_BYTES = 32
TTL_SECONDS = 10.0
_PAYLOAD_KEYS = {"tool", "args", "table_digest", "graph_generation", "nonce", "exp"}
_B64URL = re.compile(r"[A-Za-z0-9_-]+={0,2}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_NONCE = re.compile(r"[0-9a-f]{32}")


class ApprovalError(Exception):
    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def canonical(value: object) -> bytes:
    """The one JSON encoding both sides compare. ``1`` and ``true`` differ."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def new_key() -> bytes:
    return secrets.token_bytes(MIN_KEY_BYTES)


def key_from_env(value: str) -> bytes:
    """The key as hex in the environment; at least MIN_KEY_BYTES."""
    try:
        key = bytes.fromhex(value)
    except ValueError as exc:
        raise ValueError(f"{KEY_ENV} must be hex") from exc
    if len(key) < MIN_KEY_BYTES:
        raise ValueError(f"{KEY_ENV} must hold at least {MIN_KEY_BYTES} bytes")
    return key


def _sign(key: bytes, payload: bytes) -> str:
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def issue(
    key: bytes,
    *,
    tool: str,
    args: dict,
    table_digest: str,
    graph_generation: int,
    now: float | None = None,
    ttl: float = TTL_SECONDS,
) -> str:
    payload = canonical(
        {
            "tool": tool,
            "args": args,
            "table_digest": table_digest,
            "graph_generation": graph_generation,
            "nonce": secrets.token_hex(16),
            "exp": (time.time() if now is None else now) + ttl,
        }
    )
    return base64.urlsafe_b64encode(payload).decode("ascii") + "." + _sign(key, payload)


def _decode(token: object) -> tuple[bytes, str]:
    if not isinstance(token, str) or token.count(".") != 1:
        raise ApprovalError("TOKEN_INVALID", "not a token")
    body, signature = token.split(".")
    if not _B64URL.fullmatch(body) or not _HEX64.fullmatch(signature):
        raise ApprovalError("TOKEN_INVALID", "malformed token")
    try:
        payload = base64.b64decode(body, altchars=b"-_", validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ApprovalError("TOKEN_INVALID", "malformed token") from exc
    return payload, signature


def verify(
    key: bytes,
    token: object,
    *,
    tool: str,
    args: dict,
    table_digest: str,
    now: float | None = None,
) -> dict:
    """Return the payload of a valid token for exactly this call, else raise ApprovalError."""
    payload_bytes, signature = _decode(token)
    if not hmac.compare_digest(signature, _sign(key, payload_bytes)):
        raise ApprovalError("TOKEN_INVALID", "bad signature")
    try:
        payload = json.loads(payload_bytes)
    except ValueError as exc:
        raise ApprovalError("TOKEN_INVALID", "payload is not JSON") from exc
    if (
        not isinstance(payload, dict)
        or set(payload) != _PAYLOAD_KEYS
        or not isinstance(payload["nonce"], str)
        or not _NONCE.fullmatch(payload["nonce"])
        or isinstance(payload["exp"], bool)
        or not isinstance(payload["exp"], int | float)
        or not math.isfinite(payload["exp"])
        or isinstance(payload["graph_generation"], bool)
        or not isinstance(payload["graph_generation"], int)
        or not isinstance(payload["args"], dict)
    ):
        raise ApprovalError("TOKEN_INVALID", "payload shape")
    if payload["tool"] != tool:
        raise ApprovalError("TOKEN_MISMATCH", "approved for another tool")
    if canonical(payload["args"]) != canonical(args):
        raise ApprovalError("TOKEN_MISMATCH", "approved for other arguments")
    if payload["table_digest"] != table_digest:
        raise ApprovalError("TOKEN_MISMATCH", "approved against another resource table")
    if (time.time() if now is None else now) >= payload["exp"]:
        raise ApprovalError("TOKEN_EXPIRED", "approval expired")
    return payload


class NonceLedger:
    """Nonces already used in this process. ``consume`` checks and records atomically."""

    def __init__(self) -> None:
        self._seen: set[str] = set()
        self._lock = threading.Lock()

    def consume(self, nonce: str) -> None:
        with self._lock:
            if nonce in self._seen:
                raise ApprovalError("TOKEN_REUSED", "approval already used")
            self._seen.add(nonce)
