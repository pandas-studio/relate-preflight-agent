"""Probe: one store, two Relate processes.

A writer serves Bolt only, without --safe, for toolgraph (whose own reads are
unbounded MATCH ... RETURN, which --safe refuses). A reader opens the same
store with --read-only=live --safe and serves MCP only, for the agent.

Measures: can both open the store, do toolgraph init-schema and doctor pass on
the writer, how soon a Bolt write is visible through the reader's MCP
read_cypher, and what the reader refuses (write_cypher, unbounded reads).

Run: .venv/bin/python spikes/probe_split_servers.py <scratch-dir>
Prints repo-relative, credential-free lines only.
"""

from __future__ import annotations

import asyncio
import base64
import json
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

import neo4j
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from preflight.paths import DB_USER, RELATE_BIN, bolt_uri, mcp_url
from preflight.relate_server import serve_env, stop
from preflight.toolgraph_env import toolgraph_argv, toolgraph_env


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_port(port: int, proc: subprocess.Popen, timeout: float = 20) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise RuntimeError(f"port {port} not open")


async def mcp_calls(url: str, auth: str, calls: list[tuple[str, dict]]) -> list[tuple[bool, str]]:
    headers = {"Authorization": "Basic " + base64.b64encode(auth.encode()).decode()}
    out = []
    async with streamablehttp_client(url, headers=headers) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            out.append((True, "tools=" + ",".join(sorted(t.name for t in tools.tools))))
            for name, args in calls:
                res = await session.call_tool(name, args)
                text = " ".join(getattr(c, "text", "") for c in res.content)
                out.append((not res.isError, text))
    return out


def summary(ok: bool, text: str) -> str:
    """The rows of a successful read_cypher result, or the first line of an error."""
    if ok and text.startswith("{"):
        return "rows=" + json.dumps(json.loads(text).get("rows"))
    return text.replace("\n", " ")[:220]


def main(scratch: Path) -> None:
    scratch.mkdir(parents=True, exist_ok=True)
    store = scratch / "store"
    pw = secrets.token_urlsafe(24)
    bolt_port, mcp_port = free_port(), free_port()
    env = serve_env(DB_USER, pw)
    w_log = open(scratch / "writer.log", "wb")
    r_log = open(scratch / "reader.log", "wb")
    writer = subprocess.Popen(
        [
            str(RELATE_BIN),
            "serve",
            "--database",
            str(store),
            "--bolt",
            str(bolt_port),
            "--no-safe",
            "--max-traversal-depth",
            "32",
        ],
        env=env,
        stdout=w_log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )
    reader = None
    try:
        wait_port(bolt_port, writer)
        print("writer: Bolt up, --no-safe")

        tg_env = toolgraph_env(bolt_port=bolt_port, password=pw)
        for args in (["init-schema"], ["doctor"]):
            done = subprocess.run(
                toolgraph_argv(*args), env=tg_env, capture_output=True, text=True, cwd=scratch
            )
            lines = [ln for ln in done.stdout.splitlines() if "[" in ln or "Overall" in ln]
            print(f"toolgraph {' '.join(args)}: exit={done.returncode}")
            for ln in lines:
                print("   ", ln.strip()[:160])

        reader = subprocess.Popen(
            [
                str(RELATE_BIN),
                "serve",
                "--database",
                str(store),
                "--read-only=live",
                "--mcp",
                str(mcp_port),
                "--safe",
                "--max-traversal-depth",
                "32",
            ],
            env=env,
            stdout=r_log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        wait_port(mcp_port, reader)
        print("reader: MCP up, --read-only=live --safe")

        with neo4j.GraphDatabase.driver(bolt_uri(bolt_port), auth=(DB_USER, pw)) as drv:
            drv.execute_query("CREATE (:Probe {v: 1})")
            t_write = time.monotonic()
        auth = f"{DB_USER}:{pw}"
        count_q = ("read_cypher", {"statement": "MATCH (p:Probe) RETURN count(p) AS c"})
        seen = None
        for _ in range(100):
            res = asyncio.run(mcp_calls(mcp_url(mcp_port), auth, [count_q]))
            if res[1][0] and json.loads(res[1][1]).get("rows") == [{"c": 1}]:
                seen = time.monotonic() - t_write
                break
            time.sleep(0.05)
        shown = f"{seen:.2f}s" if seen is not None else "NOT within 5s"
        print(f"Bolt write visible via reader MCP after: {shown}")

        res = asyncio.run(
            mcp_calls(
                mcp_url(mcp_port),
                auth,
                [
                    ("read_cypher", {"statement": "MATCH (p:Probe) RETURN p.v AS v"}),
                    ("read_cypher", {"statement": "MATCH (p:Probe) RETURN p.v AS v LIMIT 5"}),
                    ("write_cypher", {"statement": "CREATE (:Probe {v: 2})"}),
                    ("read_cypher", {"statement": "MATCH (p:Probe) RETURN count(p) AS c"}),
                ],
            )
        )
        labels = [
            "tools/list",
            "unbounded read",
            "bounded read",
            "write_cypher CREATE",
            "count after write attempt",
        ]
        for label, (ok, text) in zip(labels, res, strict=True):
            print(f"reader {label}: {'ok' if ok else 'error'}: {summary(ok, text)}")
    finally:
        if reader is not None:
            stop(reader)
        stop(writer)
        w_log.close()
        r_log.close()
    for name in ("writer.log", "reader.log"):
        text = (scratch / name).read_text(errors="replace")
        print(f"{name} contains password: {pw in text}")
        for ln in text.splitlines():
            print(f"  {name}: {ln.replace(str(scratch), '<scratch>')[:200]}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).resolve())
