"""Probe: what --safe and --max-traversal-depth admit, on both servers of the pair.

The same statements run on the writer (Bolt, --no-safe) and through the
reader's MCP read_cypher (--read-only=live --safe), both with
--max-traversal-depth 32, over a 40-node :NEXT chain. Also: LOAD CSV of a
local file through read_cypher, and how long an expensive read runs (the
server has no query time limit flag; serve --help lists only HTTP header and
body deadlines).

Run: .venv/bin/python spikes/probe_server_options.py <scratch-dir>
"""

from __future__ import annotations

import asyncio
import base64
import json
import secrets
import socket
import sys
import time
from pathlib import Path

import neo4j
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from preflight.relate_server import relate_pair

DEPTH = 32
CASES = [
    ("unbounded read", "MATCH (c:C) RETURN c.i AS i"),
    ("read with LIMIT", "MATCH (c:C) RETURN c.i AS i LIMIT 5"),
    ("aggregate", "MATCH (c:C) RETURN count(*) AS n"),
    ("var-length *1..32", "MATCH p=(:C {i: 0})-[:NEXT*1..32]->() RETURN count(p) AS n"),
    ("var-length *1..33", "MATCH p=(:C {i: 0})-[:NEXT*1..33]->() RETURN count(p) AS n"),
    ("var-length unbounded *", "MATCH p=(:C {i: 0})-[:NEXT*]->() RETURN count(p) AS n"),
    ("cartesian product", "MATCH (a:C), (b:C) RETURN count(*) AS n"),
    ("LOAD CSV local file", "LOAD CSV FROM 'file:///etc/hosts' AS row RETURN row LIMIT 1"),
    ("expensive read (UNWIND 20M)", "UNWIND range(1, 20000000) AS x RETURN count(x) AS n"),
]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def short(text: str) -> str:
    return " ".join(text.split())[:150]


def bolt_case(driver, statement: str) -> str:
    started = time.monotonic()
    try:
        records, _, _ = driver.execute_query(statement)
        rows = [dict(r) for r in records][:3]
        return f"ok {json.dumps(rows, default=str)[:80]} ({time.monotonic() - started:.2f}s)"
    except neo4j.exceptions.Neo4jError as exc:
        return f"refused: {short(exc.message or str(exc))}"


async def mcp_cases(url: str, auth: str) -> list[str]:
    headers = {"Authorization": "Basic " + base64.b64encode(auth.encode()).decode()}
    out = []
    async with streamablehttp_client(url, headers=headers) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            for _, statement in CASES:
                started = time.monotonic()
                res = await session.call_tool("read_cypher", {"statement": statement})
                text = " ".join(getattr(c, "text", "") for c in res.content)
                if res.isError:
                    out.append(f"refused: {short(text)}")
                else:
                    rows = json.loads(text).get("rows", [])[:3]
                    elapsed = time.monotonic() - started
                    out.append(f"ok {json.dumps(rows, default=str)[:80]} ({elapsed:.2f}s)")
    return out


def main(scratch: Path) -> None:
    scratch.mkdir(parents=True, exist_ok=True)
    pw = secrets.token_urlsafe(24)
    with relate_pair(
        scratch / "store",
        bolt_port=free_port(),
        mcp_port=free_port(),
        password=pw,
        max_traversal_depth=DEPTH,
    ) as pair:
        with neo4j.GraphDatabase.driver(pair.bolt_uri, auth=(pair.user, pw)) as driver:
            driver.execute_query("UNWIND range(0, 39) AS i CREATE (:C {i: i})")
            driver.execute_query("MATCH (a:C), (b:C) WHERE b.i = a.i + 1 CREATE (a)-[:NEXT]->(b)")
            writer = [bolt_case(driver, statement) for _, statement in CASES]
        time.sleep(0.2)  # let the reader follow the writer's commits
        reader = asyncio.run(mcp_cases(pair.mcp_url, f"{pair.user}:{pw}"))
    print(f"# --max-traversal-depth {DEPTH} on both; chain of 40 :C nodes")
    for (label, statement), w, r in zip(CASES, writer, reader, strict=True):
        print(
            f"{label}\n  statement: {statement}\n  writer (Bolt, --no-safe): {w}\n"
            f"  reader (MCP read_cypher, --safe): {r}"
        )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).resolve())
