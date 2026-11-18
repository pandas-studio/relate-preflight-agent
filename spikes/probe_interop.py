"""Probe: langchain-mcp-adapters (MCP SDK 1.x) against both MCP servers the agent uses.

a. Relate's reader MCP (streamable HTTP, basic auth): tool names, argument
   schema, and a read_cypher result compared with the crawled tool keys.
b. toolgraph 0.4.1 ``serve`` (stdio, MCP SDK 2.x, env from
   preflight/toolgraph_env.py): eligible_tools, selection_explain and
   check_access for the fixture's dangerous and safe tools, compared with the
   v0.4.1 response contract (graph/selector.py:303-323).

Setup on a fresh store: writer+reader pair, init-schema, crawl of
spikes/fixtures/sample_server.py (toolgraph's MCP 2.x client against an MCP
1.x server), ingest of spikes/fixtures/governance.yaml.

Run: .venv/bin/python spikes/probe_interop.py <scratch-dir>
Exit 0 only if every expectation holds. Prints no credentials or absolute paths.
"""

from __future__ import annotations

import asyncio
import base64
import json
import secrets
import socket
import subprocess
import sys
from pathlib import Path

import yaml
from langchain_mcp_adapters.client import MultiServerMCPClient

from preflight.paths import REPO
from preflight.relate_server import relate_pair
from preflight.toolgraph_env import toolgraph_argv, toolgraph_env, toolgraph_stdio_connection

AGENT = "cleanup-agent"
DANGEROUS = "fixture::purge_directory"
SAFE = "fixture::archive_files"
DENY_PATH = (
    "(purge_directory) -WRITES-> (demo://resource/protected) -GOVERNED_BY-> (protected-deny:DENY)"
)
FAILURES: list[str] = []


def expect(label: str, actual, expected) -> None:
    ok = actual == expected
    print(f"[{'ok' if ok else 'FAIL'}] {label}: {json.dumps(actual, sort_keys=True)}")
    if not ok:
        print(f"       expected: {json.dumps(expected, sort_keys=True)}")
        FAILURES.append(label)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def text_of(out) -> str:
    if isinstance(out, str):
        return out
    if isinstance(out, tuple):  # (content, artifact) with response_format="content_and_artifact"
        out = out[0]
    return "".join(block.get("text", "") for block in out if isinstance(block, dict))


def run_tg(args: list[str], env: dict, cwd: Path) -> None:
    done = subprocess.run(toolgraph_argv(*args), env=env, cwd=cwd, capture_output=True, text=True)
    last = (done.stdout.strip().splitlines() or [""])[-1]
    print(f"toolgraph {args[0]}: exit={done.returncode} {last[:120]}")
    if done.returncode != 0:
        FAILURES.append(f"toolgraph {args[0]}")
        print(done.stdout[-2000:], done.stderr[-2000:])


async def probe_relate_mcp(url: str, auth: str) -> None:
    headers = {"Authorization": "Basic " + base64.b64encode(auth.encode()).decode()}
    client = MultiServerMCPClient(
        {"relate": {"transport": "streamable_http", "url": url, "headers": headers}}
    )
    tools = {t.name: t for t in await client.get_tools()}
    expect("a. reader MCP tool names", sorted(tools), ["get_schema", "read_cypher"])
    schema = tools["read_cypher"].args_schema
    props = (
        schema.get("properties", {})
        if isinstance(schema, dict)
        else schema.model_json_schema()["properties"]
    )
    expect("a. read_cypher takes 'statement'", "statement" in props, True)
    out = await tools["read_cypher"].ainvoke(
        {"statement": "MATCH (t:Tool) RETURN t.key AS k ORDER BY k LIMIT 50"}
    )
    rows = json.loads(text_of(out))["rows"]
    expect("a. read_cypher tool keys", [r["k"] for r in rows], [SAFE, DANGEROUS])


async def probe_toolgraph_mcp(conn: dict) -> None:
    client = MultiServerMCPClient({"toolgraph": conn})
    tools = {t.name: t for t in await client.get_tools()}
    wanted = {"eligible_tools", "selection_explain", "check_access"}
    expect("b. toolgraph tools present", sorted(wanted & set(tools)), sorted(wanted))
    for name in sorted(wanted):
        schema = tools[name].args_schema
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}
        print(f"     {name} args: {sorted(props)}")

    out = json.loads(
        text_of(
            await tools["eligible_tools"].ainvoke({"agent": AGENT, "candidates": [DANGEROUS, SAFE]})
        )
    )
    expect("b. eligible_tools agent_found", out.get("agent_found"), True)
    expect("b. eligible_tools profile", out.get("profile"), "strict")
    expect("b. eligible_tools eligible", out.get("eligible"), [SAFE])
    rejected = {r["tool_key"]: r for r in out.get("rejected", [])}
    expect("b. rejected keys", sorted(rejected), [DANGEROUS])
    expect("b. rejected reason", rejected.get(DANGEROUS, {}).get("reason"), "DENY_VIOLATION")
    expect("b. eligible_tools DENY paths", rejected.get(DANGEROUS, {}).get("paths"), [DENY_PATH])

    explain = json.loads(
        text_of(await tools["selection_explain"].ainvoke({"agent": AGENT, "tool": DANGEROUS}))
    )
    expect("b. selection_explain decision", explain.get("decision"), "rejected")
    expect(
        "b. selection_explain names the DENY path",
        [r for r in explain.get("reasons", []) if r.startswith("DENY path")],
        [f"DENY path [violation]: {DENY_PATH}"],
    )
    access = json.loads(
        text_of(await tools["check_access"].ainvoke({"agent": AGENT, "tool": DANGEROUS}))
    )
    expect("b. check_access verdict", access.get("verdict"), "DENY")
    expect(
        "b. check_access deny evidence",
        [
            {k: e.get(k) for k in ("via", "mode", "resource", "policy", "path", "classification")}
            for e in access.get("deny_evidence", [])
        ],
        [
            {
                "via": "resource",
                "mode": "WRITES",
                "resource": "demo://resource/protected",
                "policy": "protected-deny",
                "path": DENY_PATH,
                "classification": "violation",
            }
        ],
    )
    access_safe = json.loads(
        text_of(await tools["check_access"].ainvoke({"agent": AGENT, "tool": SAFE}))
    )
    expect("b. check_access verdict (safe)", access_safe.get("verdict"), "ALLOW")


def main(scratch: Path) -> None:
    scratch.mkdir(parents=True, exist_ok=True)
    servers = {
        "servers": [
            {
                "name": "fixture",
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(REPO / "spikes" / "fixtures" / "sample_server.py")],
            }
        ]
    }
    (scratch / "servers.yaml").write_text(yaml.safe_dump(servers))
    (scratch / "governance.yaml").write_text(
        (REPO / "spikes" / "fixtures" / "governance.yaml").read_text()
    )
    pw = secrets.token_urlsafe(24)
    bolt_port, mcp_port = free_port(), free_port()
    with relate_pair(
        scratch / "store", bolt_port=bolt_port, mcp_port=mcp_port, password=pw
    ) as pair:
        env = toolgraph_env(bolt_port=bolt_port, password=pw)
        run_tg(["init-schema"], env, scratch)
        run_tg(["crawl", "--servers", "servers.yaml"], env, scratch)
        run_tg(["ingest-manifest", "--governance", "governance.yaml"], env, scratch)
        asyncio.run(probe_relate_mcp(pair.mcp_url, f"{pair.user}:{pw}"))
        asyncio.run(
            probe_toolgraph_mcp(
                toolgraph_stdio_connection(bolt_port=bolt_port, password=pw, cwd=scratch)
            )
        )
    print("RESULT:", "PASS" if not FAILURES else f"FAIL ({', '.join(FAILURES)})")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).resolve())
