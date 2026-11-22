"""Fixed locations and constants shared by the scripts and the agent."""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

RELATE_VERSION = "1.1.0"
RELATE_AGENT = f"Relate/{RELATE_VERSION}"
RELATE_MCP_SERVER_INFO = {"name": "relate-mcp", "version": RELATE_VERSION}
RELATE_BIN = (
    REPO / ".tools" / f"relate-{RELATE_VERSION}" / ("relate.exe" if os.name == "nt" else "relate")
)

STATE_DIR = REPO / ".relate"
DEFAULT_STORE = STATE_DIR / "store"
AUTH_FILE = STATE_DIR / "auth"
TOOLGRAPH_CONFIG = STATE_DIR / "toolgraph.json"

DEFAULT_BOLT_PORT = 17687
DEFAULT_MCP_PORT = 17475
DB_USER = "neo4j"
HOST = "127.0.0.1"

TOOLGRAPH_VENV = REPO / "envs" / "toolgraph" / ".venv"
TOOLGRAPH_BIN = TOOLGRAPH_VENV / ("Scripts/toolgraph.exe" if os.name == "nt" else "bin/toolgraph")

# Environment keys a child process may inherit. Everything else is dropped, so
# configuration can only arrive through the values this repo sets explicitly.
OS_ENV_KEYS = (
    "PATH",
    "HOME",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "SYSTEMROOT",
    "USERPROFILE",
)

# Set in every child environment os_env builds, over any inherited value. The
# Relate CLI collects usage metrics by default, and DO_NOT_TRACK=1 is its
# opt-out. Measured on the pinned binary, macOS arm64 (spikes/probe_telemetry.py,
# spikes/results/relate-telemetry.txt): a query with it added no telemetry file,
# also over a persisted `relate telemetry on` and with RELATE_TELEMETRY=on.
CHILD_ENV = {"DO_NOT_TRACK": "1"}


def bolt_uri(port: int) -> str:
    return f"bolt://{HOST}:{port}"


def mcp_url(port: int) -> str:
    return f"http://{HOST}:{port}/mcp"


def os_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """The allowlisted OS keys from ``base`` (default: this process's env), plus ``CHILD_ENV``."""
    source = os.environ if base is None else base
    return {k: source[k] for k in OS_ENV_KEYS if k in source} | CHILD_ENV
