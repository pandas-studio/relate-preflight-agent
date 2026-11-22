"""Langfuse tracing (live runs only), measured against a local server that stands in for Langfuse.

No test here opens a connection outside loopback.
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import json
import os
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

import demo.__main__ as demo_main
import demo.tracing as demo_tracing
from demo.agent import READ_TOOLS, Guarded, build_graph
from demo.replay import ScriptedModel, load_replay
from demo.tracing import (
    BASE_URL,
    PUBLIC_KEY,
    SECRET_KEY,
    Settings,
    Tracing,
    TracingError,
    http_proxies,
    open_tracing,
    read_settings,
    traced_config,
)
from preflight.apikey import is_https_url
from preflight.paths import CHILD_ENV, OS_ENV_KEYS, REPO
from preflight.toolgraph_env import toolgraph_env
from tests.test_replay_unit import ALLOW, FakeGate, FakeSession

PK, SK = "pk-lf-dotenv-0000000000000000", "sk-lf-dotenv-SECRETSECRETSECRET"
SHELL = {
    "LANGFUSE_BASE_URL": "http://127.0.0.1:9",
    "LANGFUSE_HOST": "http://127.0.0.1:8",
    "LANGFUSE_PUBLIC_KEY": "pk-lf-shell-000000000000000000",
    "LANGFUSE_SECRET_KEY": "sk-lf-shell-000000000000000000",
}


class Langfuse(BaseHTTPRequestHandler):
    """Answers the project list with ``status``; records every request (credentials decoded)."""

    status = 200
    malformed = False  # a 200 whose project list does not have the API's shape
    seen: list[dict] = []

    def _any(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.headers.get("Content-Encoding") == "gzip":
            raw = gzip.decompress(raw)
        auth = self.headers.get("Authorization", "")
        user = base64.b64decode(auth.split()[1]).decode() if auth.startswith("Basic ") else ""
        self.seen.append({"method": self.command, "path": self.path, "auth": user, "body": raw})
        body = {
            "data": [
                {"id": "p", "name": "p", "metadata": {}, "organization": {"id": "o", "name": "o"}}
            ]
        }
        if self.malformed:
            body = {"data": [{"id": "p"}]}
        data = json.dumps(body if self.status == 200 else {"message": "no"}).encode()
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = _any

    def log_message(self, *args):
        pass


_PROXY_ENV = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
_REAL_CONNECT = socket.socket.connect


@pytest.fixture(autouse=True)
def loopback_only(monkeypatch):
    """No proxy, and any connection outside loopback fails the test instead of leaving."""
    for name in _PROXY_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "*")
    refused: list = []

    def connect(sock, address):
        host = address[0] if isinstance(address, tuple) else address
        if isinstance(host, str) and host not in ("127.0.0.1", "::1", "localhost"):
            refused.append(host)
            raise OSError(f"test refused a connection to {host}")
        return _REAL_CONNECT(sock, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    yield
    assert refused == []


@pytest.fixture
def server():
    Langfuse.seen, Langfuse.status, Langfuse.malformed = [], 200, False
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Langfuse)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()


def _settings(srv) -> Settings:
    """A public key of its own: langfuse keeps one client resource per public key per
    process, so a key reused across tests would keep the first test's endpoint."""
    return Settings(_pk(srv), SK, f"http://127.0.0.1:{srv.server_port}")


def _pk(srv) -> str:
    return f"pk-lf-test-{srv.server_port:05d}-0000000000"


def _env(tmp_path, lines: str) -> Path:
    path = tmp_path / ".env"
    path.write_text(lines, encoding="utf-8")
    return path


# ---------------------------------------------------------------- settings from .env only


def test_settings_come_from_env_file_only(tmp_path, monkeypatch):
    for k, v in SHELL.items():
        monkeypatch.setenv(k, v)
    assert read_settings(_env(tmp_path, "ANTHROPIC_API_KEY=x\n")) is None
    assert read_settings(tmp_path / "absent") is None
    env = _env(
        tmp_path,
        f"{PUBLIC_KEY}={PK}\n{SECRET_KEY}='{SK}'\n{BASE_URL}=https://cloud.langfuse.com\n",
    )
    got = read_settings(env)
    assert got == Settings(PK, SK, "https://cloud.langfuse.com")
    assert all(v not in repr(got) for v in (PK, SK, "langfuse.com"))
    assert {k: os.environ[k] for k in SHELL} == SHELL  # read, not exported


def test_settings_need_all_three(tmp_path):
    with pytest.raises(SystemExit) as exc:
        read_settings(_env(tmp_path, f"{PUBLIC_KEY}={PK}\n{SECRET_KEY}={SK}\n"))
    assert BASE_URL in str(exc.value) and SK not in str(exc.value)


@pytest.mark.parametrize(
    "url",
    [
        "http://cloud.langfuse.com",
        "http://localhost.example.com:3000",
        "http://127.0.0.2:3000",
        "http://10.0.0.1:3000",
        "https://",
        "https://user:SECRET@cloud.langfuse.com",
        "https://SECRET@cloud.langfuse.com",
        "https://cloud.langfuse.com/?SECRET=1",
        "https://cloud.langfuse.com/#SECRET",
        "https://cloud.langfuse.com:SECRET",
        "https://cloud.langfuse .com",
        "cloud.langfuse.com",
    ],
)
def test_a_bad_base_url_stops_without_echoing_it(tmp_path, url):
    assert not is_https_url(url)
    env = _env(tmp_path, f"{PUBLIC_KEY}={PK}\n{SECRET_KEY}={SK}\n{BASE_URL}={url}\n")
    with pytest.raises(SystemExit) as exc:
        read_settings(env)
    assert BASE_URL in str(exc.value)
    assert "SECRET" not in str(exc.value) and "langfuse.com" not in str(exc.value)


@pytest.mark.parametrize(
    "url",
    [
        "https://cloud.langfuse.com",
        "https://us.cloud.langfuse.com/",
        "https://h:8443/lf",
        "http://localhost:3000",
        "http://127.0.0.1:3000/",
        "http://[::1]:3000",
    ],
)
def test_good_base_urls(url):
    assert is_https_url(url)


def test_a_bad_key_stops_without_echoing_it(tmp_path):
    env = _env(
        tmp_path,
        f"{PUBLIC_KEY}={PK}\n{SECRET_KEY}=sk SECRETSECRETSECRET\n{BASE_URL}=https://h\n",
    )
    with pytest.raises(SystemExit) as exc:
        read_settings(env)
    assert SECRET_KEY in str(exc.value) and "SECRET" not in str(exc.value).replace(SECRET_KEY, "")


# ---------------------------------------------------------------- the client, measured


def test_constructor_values_outrank_the_shell(server, monkeypatch):
    """The SDK measured: endpoint and keys are the constructor's even with other LANGFUSE_*
    exported, and the env is untouched. (A live run refuses that shell anyway.)"""
    for k, v in SHELL.items():
        monkeypatch.setenv(k, v)
    tracing = Tracing(_settings(server))
    tracing.shutdown()
    assert [(r["method"], r["path"], r["auth"]) for r in Langfuse.seen] == [
        ("GET", "/api/public/projects", f"{_pk(server)}:{SK}")
    ]
    assert {k: os.environ[k] for k in SHELL} == SHELL


@pytest.mark.parametrize("status", [401, 403, 500])
def test_a_failed_auth_check_stops_the_run(server, status):
    Langfuse.status = status
    with pytest.raises(TracingError, match="auth check failed") as exc:
        Tracing(_settings(server))
    assert SK not in str(exc.value)


def test_an_unreachable_langfuse_stops_the_run():
    with pytest.raises(TracingError, match="ConnectError"):
        Tracing(Settings("pk-lf-unreachable-000000000", SK, "http://127.0.0.1:9"), timeout=2)


def test_a_malformed_auth_answer_stops_the_run(server):
    Langfuse.malformed = True
    with pytest.raises(TracingError, match="auth check failed"):
        Tracing(_settings(server))


def test_a_client_with_tracing_switched_off_stops_the_run(server, monkeypatch):
    """Measured: LANGFUSE_TRACING_ENABLED=false wins over tracing_enabled=True."""
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    with pytest.raises(TracingError, match="tracing disabled"):
        Tracing(_settings(server))


@pytest.mark.parametrize(
    "shell",
    [
        {"LANGFUSE_TRACING_ENABLED": "false"},
        {"LANGFUSE_SAMPLE_RATE": "0"},
        SHELL,
        {"OTEL_SDK_DISABLED": "true"},
        {"OTEL_TRACES_SAMPLER": "always_off"},
        {"OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:9"},
    ],
)
def test_a_live_run_refuses_langfuse_settings_in_the_shell(tmp_path, shell):
    env = _env(tmp_path, f"{PUBLIC_KEY}={PK}\n{SECRET_KEY}={SK}\n{BASE_URL}=https://h.example\n")
    with pytest.raises(TracingError, match="unset") as exc:
        open_tracing(env, environ=dict(shell))
    assert str(sorted(shell)) in str(exc.value)
    assert all(v not in str(exc.value) for v in shell.values())


@pytest.mark.parametrize(
    "proxy",
    [
        {"HTTP_PROXY": "http://proxy.example:8080"},
        {"all_proxy": "socks5://p:1080"},
        {"http://localhost_proxy": "http://proxy.example:8080"},  # requests' per-host keys
        {"all://localhost_proxy": "http://proxy.example:8080"},
        {"all://127.0.0.1_proxy": "http://proxy.example:8080"},
        {"HTTPS_PROXY": "http://proxy.example:8080"},
    ],
)
def test_a_plain_http_langfuse_refuses_a_proxy(tmp_path, proxy):
    """http is allowed to loopback only, and a proxy would carry the credentials off it."""
    lines = f"{PUBLIC_KEY}={PK}\n{SECRET_KEY}={SK}\n{BASE_URL}=http://localhost:3000\n"
    env = _env(tmp_path, lines)
    with pytest.raises(TracingError, match="plain http and a proxy") as exc:
        open_tracing(env, environ=dict(proxy))
    assert str(sorted(proxy)) in str(exc.value)
    assert all(v not in str(exc.value) for v in proxy.values())


def test_the_proxy_check_reads_the_system_settings(monkeypatch):
    import urllib.request

    monkeypatch.setattr(urllib.request, "getproxies", lambda: {"ftp": "http://sys:1"})
    assert http_proxies({}, system=True) == ["system proxy settings"]
    assert http_proxies({}, system=False) == []
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {})
    assert http_proxies({}, system=True) == []
    assert http_proxies({"NO_PROXY": "*", "no_proxy": "localhost", "HTTP_PROXY": " "}) == []


def test_an_https_langfuse_does_not_mind_a_proxy(server, tmp_path, monkeypatch):
    """The proxy check is for plain http only (https keeps the credentials encrypted)."""
    env = _env(tmp_path, f"{PUBLIC_KEY}={PK}\n{SECRET_KEY}={SK}\n{BASE_URL}=https://h.example\n")
    seen = {}

    def fake(settings, **options):
        seen["settings"] = settings
        return "tracing"

    monkeypatch.setattr(demo_tracing, "Tracing", fake)
    assert open_tracing(env, environ={"HTTP_PROXY": "http://proxy.example:8080"}) == "tracing"
    assert seen["settings"].base_url == "https://h.example"


def test_without_langfuse_values_there_is_no_tracing(tmp_path):
    assert open_tracing(tmp_path / "absent", environ=dict(SHELL)) is None


_EXPORT = """
import sys
from langchain_core.runnables import RunnableLambda
from demo.tracing import Settings, Tracing
tracing = Tracing(Settings(*sys.argv[1:4]))
RunnableLambda(lambda x: x).invoke(1, {"callbacks": [tracing.handler]})
tracing.shutdown()
"""


@pytest.mark.parametrize(
    ("otel", "exported"),
    [
        ({}, True),
        ({"OTEL_SDK_DISABLED": "true"}, False),
        ({"OTEL_TRACES_SAMPLER": "always_off"}, False),
    ],
)
def test_otel_settings_in_the_shell_switch_tracing_off(server, otel, exported):
    """Why a live run refuses OTEL_* (measured in a fresh process, since OpenTelemetry reads
    its env once): with these set the client still comes up and authenticates, and the
    local server receives no trace."""
    env = {k: os.environ[k] for k in OS_ENV_KEYS if k in os.environ}
    env |= {"NO_PROXY": "*"} | otel
    s = _settings(server)
    done = subprocess.run(
        [sys.executable, "-I", "-c", _EXPORT, s.public_key, s.secret_key, s.base_url],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr[-500:]
    paths = [r["path"] for r in Langfuse.seen]
    assert "/api/public/projects" in paths
    assert any(p.endswith("/otel/v1/traces") for p in paths) is exported


def test_an_auth_check_that_returns_false_stops_the_run(server, monkeypatch):
    from langfuse import Langfuse as Client

    monkeypatch.setattr(Client, "auth_check", lambda self: False)
    with pytest.raises(TracingError, match="auth check failed"):
        Tracing(_settings(server))


# ---------------------------------------------------------------- what a traced run exports

THREAD = {
    "source": "scripted",
    "threads": [
        {
            "id": "t",
            "task": "archive tmp-1",
            "steps": [
                {
                    "ai": {
                        "id": "ai-1",
                        "tool_calls": [
                            {"id": "c1", "name": "archive", "args": {"item_id": "tmp-1"}}
                        ],
                    }
                },
                {
                    "expect": [
                        {
                            "tool_call_id": "c1",
                            "name": "archive",
                            "status": "success",
                            "content": {
                                "allow": True,
                                "code": "ALLOW",
                                "result": {"archived": ["tmp-1"]},
                            },
                        }
                    ],
                    "ai": {"id": "ai-2", "content": "archived tmp-1"},
                },
            ],
            "files": {"dirs": [], "files": {}},
        }
    ],
}


def _read_tools():
    return [
        StructuredTool.from_function(lambda: "{}", name=name, description=name)
        for name in READ_TOOLS
    ]


def test_a_traced_run_exports_its_tool_calls_but_not_the_token(server, tmp_path):
    path = tmp_path / "r.yaml"
    path.write_text(yaml.safe_dump(THREAD), encoding="utf-8")
    thread = load_replay(path).threads[0]
    tracing = Tracing(_settings(server))
    session = FakeSession()
    app = build_graph(
        ScriptedModel(thread=thread, instance_id="x"),
        _read_tools(),
        Guarded(FakeGate(ALLOW), session),
        MemorySaver(),
    )
    config = tracing.config({"configurable": {"thread_id": "t"}}, "sess-c10-trace")
    state = asyncio.run(app.ainvoke({"messages": [thread.human], "gate_log": []}, config))
    tracing.shutdown()
    assert state["messages"][-1].content == "archived tmp-1"
    assert session.calls[0][2] == {"preflight/approval": ALLOW.token}  # the token went to _meta
    traces = [r for r in Langfuse.seen if r["path"].endswith("/otel/v1/traces")]
    assert traces and all(r["auth"] == f"{_pk(server)}:{SK}" for r in traces)
    exported = b"".join(r["body"] for r in traces)
    for seen in (b"archive", b"tmp-1", b"ALLOW", b"session.id", b"sess-c10-trace"):
        assert seen in exported, seen
    assert ALLOW.token.encode() not in exported and b"preflight/approval" not in exported


def test_traced_config_keeps_the_thread():
    class Seen(BaseCallbackHandler):
        def __init__(self):
            self.starts = 0

        def on_chain_start(self, *args, **kwargs):
            self.starts += 1

    graph = StateGraph(MessagesState)
    graph.add_node("n", lambda state: {"messages": [("ai", "ok")]})
    graph.add_edge(START, "n")
    graph.add_edge("n", END)
    saver = MemorySaver()
    app = graph.compile(checkpointer=saver)
    base = {"configurable": {"thread_id": "t-1"}, "recursion_limit": 7}
    handler = Seen()
    config = traced_config(base, handler, "t-1")
    assert base == {"configurable": {"thread_id": "t-1"}, "recursion_limit": 7}  # not mutated
    assert config["recursion_limit"] == 7 and config["metadata"] == {"langfuse_session_id": "t-1"}
    app.invoke({"messages": [("human", "hi")]}, config)
    stored = saver.get_tuple({"configurable": {"thread_id": "t-1"}})
    assert [m.content for m in stored.checkpoint["channel_values"]["messages"]] == ["hi", "ok"]
    assert handler.starts > 0


# ---------------------------------------------------------------- replay and isolation


def test_the_demo_entry_point_does_not_load_langfuse():
    code = "import sys, demo.__main__; print('langfuse' in sys.modules)"
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], cwd=REPO, capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "False"


def test_a_tracing_failure_stops_the_live_run_before_any_server(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(demo_main, "read_key", lambda name: "k" * 24)

    def refuse():
        raise TracingError("Langfuse auth check failed: UnauthorizedError")

    def no_runtime(*args, **kwargs):
        raise AssertionError("the runtime started")

    monkeypatch.setattr(demo_main, "open_tracing", refuse)
    monkeypatch.setattr(demo_main, "open_runtime", no_runtime)
    assert asyncio.run(demo_main.run_live("task", tmp_path)) == 2
    assert "auth check failed" in capsys.readouterr().err


class FakeTracing:
    def __init__(self):
        self.shutdowns = 0

    def config(self, base, session_id):
        return traced_config(base, "handler", session_id)

    def shutdown(self):
        self.shutdowns += 1


@pytest.mark.parametrize("traced", [True, False])
@pytest.mark.parametrize("fails", [False, True])
def test_run_live_forwards_the_traced_config_and_always_shuts_down(
    monkeypatch, tmp_path, traced, fails
):
    tracing = FakeTracing() if traced else None
    seen = {}

    async def agent(task, workdir, openai_key, api_key, config):
        seen["config"] = config
        if fails:
            raise RuntimeError("the runtime failed")
        return {"messages": [], "gate_log": []}

    monkeypatch.setattr(demo_main, "read_key", lambda name: "k" * 24)
    monkeypatch.setattr(demo_main, "open_tracing", lambda: tracing)
    monkeypatch.setattr(demo_main, "_live_agent", agent)
    if fails:
        with pytest.raises(RuntimeError, match="runtime failed"):
            asyncio.run(demo_main.run_live("task", tmp_path))
    else:
        assert asyncio.run(demo_main.run_live("task", tmp_path)) == 0
    config = seen["config"]
    thread = config["configurable"]["thread_id"]
    assert thread.startswith("live-") and config["recursion_limit"] == demo_main.RECURSION_LIMIT
    if traced:
        assert config["callbacks"] == ["handler"]
        assert config["metadata"] == {"langfuse_session_id": thread}
        assert tracing.shutdowns == 1
    else:
        assert "callbacks" not in config and "metadata" not in config


def test_langfuse_values_never_reach_a_child_process(monkeypatch, tmp_path):
    """toolgraph's env is an allowlist (search_tools': tests/test_search_tokens_embeddings.py)."""
    for k, v in SHELL.items():
        monkeypatch.setenv(k, v)
    env = toolgraph_env(bolt_port=1, password="pw", config_path=tmp_path / "toolgraph.json")
    assert not [k for k in env if k.startswith("LANGFUSE")]
    rest = {k for k in env if not k.startswith(("TOOLGRAPH", "NEO4J", "PY"))}
    assert set(OS_ENV_KEYS) | set(CHILD_ENV) >= rest
