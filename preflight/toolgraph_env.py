"""How every toolgraph process is started: the CLI (scripts/tg) and the stdio
MCP server the agent talks to.

Toolgraph 0.4.1 lives in its own virtualenv (envs/toolgraph) because its MCP
SDK major version differs from the one langchain-mcp-adapters needs. Its
console script is run directly, not through ``uv run``, so no ``UV_*``
variable and no implicit sync can change what runs.

The child environment is built from an allowlist: the OS keys in
``preflight.paths.OS_ENV_KEYS``, the fixed ``preflight.paths.CHILD_ENV`` and
the values set here. Toolgraph's CLI loads ``./.env`` from the caller's
working directory (v0.4.1
``config.py:load_dotenv_file``); ``PYTHON_DOTENV_DISABLED=1`` turns that off
(python-dotenv 1.2.4 ``main.py:418``), so the API key in this repo's ``.env``
never reaches toolgraph. The caller's working directory is kept, so relative
``--servers``/``--governance`` paths work as typed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from preflight import auth
from preflight.paths import (
    DB_USER,
    DEFAULT_BOLT_PORT,
    TOOLGRAPH_BIN,
    TOOLGRAPH_CONFIG,
    bolt_uri,
    os_env,
)

_CONFIG = {"schema_version": 1, "backend": "neo4j"}


def ensure_toolgraph_config(path: Path = TOOLGRAPH_CONFIG) -> Path:
    """A 0600 runtime config naming the neo4j backend.

    Pinning ``TOOLGRAPH_CONFIG`` to this file hides any ``.toolgraph/config.json``
    in the caller's working directory (for example one selecting Ladybug).
    """
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    body = json.dumps(_CONFIG) + "\n"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        if json.loads(path.read_text(encoding="utf-8")) != _CONFIG:
            raise RuntimeError(f"{path} was changed; delete it to regenerate") from None
        if os.name != "nt":
            os.chmod(path, 0o600)
        return path
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(body)
    return path


def toolgraph_env(
    *,
    bolt_port: int = DEFAULT_BOLT_PORT,
    password: str | None = None,
    base_env: dict[str, str] | None = None,
    config_path: Path = TOOLGRAPH_CONFIG,
) -> dict[str, str]:
    env = os_env(base_env)
    env.update(
        {
            "TOOLGRAPH_BACKEND": "neo4j",
            "TOOLGRAPH_CONFIG": str(ensure_toolgraph_config(config_path)),
            "NEO4J_URI": bolt_uri(bolt_port),
            "NEO4J_USER": DB_USER,
            "NEO4J_PASSWORD": password if password is not None else auth.read_password(),
            "NEO4J_DATABASE": "neo4j",
            "PYTHON_DOTENV_DISABLED": "1",
        }
    )
    return env


def toolgraph_argv(*args: str) -> list[str]:
    if not TOOLGRAPH_BIN.is_file():
        raise FileNotFoundError(
            f"{TOOLGRAPH_BIN} is missing; run `uv sync --frozen --project envs/toolgraph`"
        )
    return [str(TOOLGRAPH_BIN), *args]


def toolgraph_stdio_connection(
    *,
    bolt_port: int = DEFAULT_BOLT_PORT,
    password: str | None = None,
    cwd: Path | None = None,
) -> dict:
    """A langchain-mcp-adapters stdio connection for ``toolgraph serve``.

    The MCP SDK's stdio client adds its own inherited keys (``HOME``,
    ``LOGNAME``, ``PATH``, ``SHELL``, ``TERM``, ``USER``) to this env; none of
    them configures toolgraph.
    """
    return {
        "transport": "stdio",
        "command": toolgraph_argv()[0],
        "args": ["serve"],
        "env": toolgraph_env(bolt_port=bolt_port, password=password),
        "cwd": str(cwd) if cwd is not None else None,
    }
