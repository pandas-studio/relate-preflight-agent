"""API keys for live runs, read from the repository's ``.env`` only.

Replays never call this. A value must be a single token of ``[A-Za-z0-9_-]``
(20+ characters); anything else stops with a message that never echoes it.
``ANTHROPIC_API_KEY`` drives the live model, ``OPENAI_API_KEY`` the live
embeddings of the search index and ``search_tools``.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from preflight.paths import REPO

ENV_FILE = REPO / ".env"
ANTHROPIC = "ANTHROPIC_API_KEY"
OPENAI = "OPENAI_API_KEY"
_KEY = re.compile(r"[A-Za-z0-9_-]{20,}")


def read_key(env: Path = ENV_FILE, name: str = ANTHROPIC) -> str | None:
    if not env.is_file():
        return None
    for line in env.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == name:
            value = value.strip().strip("'\"").strip()
            if not _KEY.fullmatch(value):
                # Never echo the value: a malformed key can end up in an exception message.
                sys.exit(f"{name} in .env is not a single token of [A-Za-z0-9_-]")
            return value
    return None
