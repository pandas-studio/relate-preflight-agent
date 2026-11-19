"""Values for live runs, read from the repository's ``.env`` only.

Replays never call this, and the shell environment is never consulted: ``.env``
is the one source. Each value has its own check. API keys must be a single
token of ``[A-Za-z0-9_-]`` (20+ characters); ``LANGFUSE_BASE_URL`` must be an
``https`` URL with a host and no user info, query or fragment, or ``http`` to a
loopback host (a self-hosted Langfuse on this machine: nothing leaves it). A value that
fails its check stops the run with a message that names the variable and never
echoes the value.

``ANTHROPIC_API_KEY`` drives the live model, ``OPENAI_API_KEY`` the live
embeddings of the search index and ``search_tools``, and the three
``LANGFUSE_*`` values the optional live tracing (``demo/tracing.py``).
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

from preflight.paths import REPO

ENV_FILE = REPO / ".env"
ANTHROPIC = "ANTHROPIC_API_KEY"
OPENAI = "OPENAI_API_KEY"
_KEY = re.compile(r"[A-Za-z0-9_-]{20,}")


def is_token(value: str) -> bool:
    """a single token of [A-Za-z0-9_-]"""
    return _KEY.fullmatch(value) is not None


LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")


def is_https_url(value: str) -> bool:
    """an https URL (http only for localhost) with a host and no user info, query or fragment"""
    if any(c.isspace() or not c.isprintable() for c in value):
        return False
    try:
        parts = urlsplit(value)
        parts.port  # noqa: B018  (raises on a malformed port)
    except ValueError:
        return False
    loopback = parts.hostname in LOOPBACK_HOSTS
    return (
        (parts.scheme == "https" or (parts.scheme == "http" and loopback))
        and bool(parts.hostname)
        and parts.username is None
        and parts.password is None
        and not parts.query
        and not parts.fragment
        and "?" not in value
        and "#" not in value
    )


def read_value(name: str, check: Callable[[str], bool], env: Path = ENV_FILE) -> str | None:
    """``name``'s value in ``env``, or None when the file or the line is absent."""
    if not env.is_file():
        return None
    for line in env.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == name:
            value = value.strip().strip("'\"").strip()
            if not check(value):
                # Never echo the value: a malformed key can end up in an exception message.
                sys.exit(f"{name} in .env is not {check.__doc__}")
            return value
    return None


def read_key(env: Path = ENV_FILE, name: str = ANTHROPIC) -> str | None:
    return read_value(name, is_token, env)
