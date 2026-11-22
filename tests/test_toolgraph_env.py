"""The environment every toolgraph process gets (preflight/toolgraph_env.py)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from preflight.paths import CHILD_ENV, OS_ENV_KEYS, TOOLGRAPH_VENV
from preflight.relate_server import relate_writer
from preflight.toolgraph_env import toolgraph_argv, toolgraph_env, toolgraph_stdio_connection

POISON = {
    "NEO4J_URI": "bolt://wrong.invalid:1",
    "NEO4J_PASSWORD": "inherited-password",
    "ANTHROPIC_API_KEY": "sk-inherited",
    "TOOLGRAPH_SERVERS": "/inherited/servers.yaml",
    "TOOLGRAPH_BACKEND": "ladybug",
    "UV_ENV_FILE": "/inherited/.env",
    "UV_WORKING_DIR": "/inherited",
    "PYTHONPATH": "/inherited",
}
OURS = {
    "TOOLGRAPH_BACKEND",
    "TOOLGRAPH_CONFIG",
    "NEO4J_URI",
    "NEO4J_USER",
    "NEO4J_PASSWORD",
    "NEO4J_DATABASE",
    "PYTHON_DOTENV_DISABLED",
}
DOTENV = (
    "ANTHROPIC_API_KEY=sk-from-dotenv\n"
    "NEO4J_URI=bolt://dotenv.invalid:2\n"
    "TOOLGRAPH_BACKEND=ladybug\n"
    "EXTRA_FROM_DOTENV=1\n"
)


@pytest.fixture
def poisoned_cwd(tmp_path: Path) -> Path:
    """A working directory with a .env and a Ladybug config, as a user's repo might have."""
    (tmp_path / ".env").write_text(DOTENV)
    (tmp_path / ".toolgraph").mkdir()
    (tmp_path / ".toolgraph" / "config.json").write_text(
        json.dumps({"schema_version": 1, "backend": "ladybug", "db_path": "x.lbug"})
    )
    return tmp_path


def test_env_is_the_allowlist_plus_our_values(password):
    base = {"PATH": "/bin", "HOME": "/home/x", "SHELL": "/bin/zsh", **POISON}
    env = toolgraph_env(bolt_port=12345, password=password, base_env=base)
    assert set(env) == {"PATH", "HOME"} | set(CHILD_ENV) | OURS
    assert env["PATH"] == "/bin" and env["HOME"] == "/home/x"
    assert env["TOOLGRAPH_BACKEND"] == "neo4j"
    assert env["NEO4J_URI"] == "bolt://127.0.0.1:12345"
    assert env["NEO4J_USER"] == "neo4j"
    assert env["NEO4J_PASSWORD"] == password
    assert env["PYTHON_DOTENV_DISABLED"] == "1"
    assert {k: env[k] for k in CHILD_ENV} == CHILD_ENV
    assert set(OS_ENV_KEYS) | set(CHILD_ENV) >= set(env) - OURS


@pytest.mark.relate
def test_toolgraph_dotenv_loader_reads_nothing(poisoned_cwd, password, monkeypatch):
    """Toolgraph's own load_dotenv_file() in the real toolgraph venv, in a cwd with a .env."""
    for key, value in POISON.items():
        monkeypatch.setenv(key, value)
    env = toolgraph_env(bolt_port=12345, password=password)
    code = (
        "import json, os; from toolgraph import config; config.load_dotenv_file(); "
        "print(json.dumps(dict(os.environ)))"
    )
    python = TOOLGRAPH_VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    done = subprocess.run(
        [str(python), "-c", code], env=env, cwd=poisoned_cwd, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    child = json.loads(done.stdout)
    # macOS adds __CF_USER_TEXT_ENCODING to every process; it configures nothing.
    child.pop("__CF_USER_TEXT_ENCODING", None)
    assert child == env


@pytest.mark.relate
def test_cli_reaches_our_server_from_a_poisoned_cwd(poisoned_cwd, password, ports, monkeypatch):
    for key, value in POISON.items():
        monkeypatch.setenv(key, value)
    bolt_port, _ = ports
    with relate_writer(poisoned_cwd / "store", bolt_port=bolt_port, password=password):
        done = subprocess.run(
            toolgraph_argv("check"),
            env=toolgraph_env(bolt_port=bolt_port, password=password),
            cwd=poisoned_cwd,
            capture_output=True,
            text=True,
            timeout=60,
        )
    assert done.returncode == 0, done.stdout + done.stderr
    assert (
        done.stdout.strip().splitlines()[-1]
        == f"OK: backend=neo4j uri=bolt://127.0.0.1:{bolt_port}"
    )


DUMP_SERVER = """
import json, os
from mcp.server.fastmcp import FastMCP
mcp = FastMCP("env-dump")
@mcp.tool()
def env() -> str:
    return json.dumps(dict(os.environ))
mcp.run()
"""


@pytest.mark.relate
def test_stdio_connection_env_as_the_child_sees_it(poisoned_cwd, password, monkeypatch):
    """The stdio path: build the connection as the agent does, swap only the command."""
    import asyncio

    from langchain_mcp_adapters.client import MultiServerMCPClient

    for key, value in POISON.items():
        monkeypatch.setenv(key, value)
    conn = toolgraph_stdio_connection(bolt_port=12345, password=password, cwd=poisoned_cwd)
    expected = dict(conn["env"])
    conn["command"] = sys.executable
    conn["args"] = ["-c", DUMP_SERVER]
    conn["env"] = {**conn["env"], "PYTHONPATH": os.pathsep.join(sys.path)}

    async def dump() -> dict:
        tools = await MultiServerMCPClient({"dump": conn}).get_tools()
        (tool,) = tools
        out = await tool.ainvoke({})
        text = out if isinstance(out, str) else out[0]["text"]
        return json.loads(text)

    child = asyncio.run(dump())
    child.pop("__CF_USER_TEXT_ENCODING", None)
    child.pop("PYTHONPATH")
    sdk_added = {"HOME", "LOGNAME", "PATH", "SHELL", "TERM", "USER"}
    assert {k: child[k] for k in expected} == expected
    assert set(child) - set(expected) <= sdk_added
    for key in POISON:
        if key not in OURS:
            assert key not in child


@pytest.mark.relate
def test_scripts_tg_cannot_be_shadowed_from_cwd_or_pythonpath(tmp_path):
    shadow = tmp_path / "preflight"
    shadow.mkdir()
    (shadow / "__init__.py").write_text("")
    (shadow / "tg.py").write_text("print('SHADOWED')\n")
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    done = subprocess.run(
        [str(Path(__file__).resolve().parent.parent / "scripts" / "tg"), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "SHADOWED" not in done.stdout
    # Either outcome proves the repo's own preflight.tg ran: with a password file
    # it execs toolgraph, on a fresh clone it says how to create one.
    from preflight.paths import AUTH_FILE
    from preflight.tg import NO_AUTH

    if AUTH_FILE.is_file():
        assert done.returncode == 0, done.stderr
        assert "Usage: toolgraph" in done.stdout
    else:
        assert done.returncode == 1
        assert done.stderr.strip() == NO_AUTH
        assert "Traceback" not in done.stderr
