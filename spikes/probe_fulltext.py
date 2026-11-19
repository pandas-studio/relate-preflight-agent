"""Probe: which fixture tools a full-text query term finds, through the agent's own path.

A fresh store and Relate writer/reader pair, the demo pipeline
(``preflight.pipeline.prepare_graph``, which ends by creating the
``tool_text`` index), then each term below through the reader MCP's
``read_cypher``, the same statement the replay uses. Expected keys are
written by hand from the four English fixture descriptions (``disk_usage``
is described in Korean and matches none of these terms); the order is score
descending, then key.

Also checked: ``CREATE FULLTEXT INDEX ... IF NOT EXISTS`` run again is
accepted and the plain ``CREATE`` is refused with IndexAlreadyExists.

Run: .venv/bin/python -I spikes/probe_fulltext.py <scratch-dir>
"""

from __future__ import annotations

import asyncio
import base64
import json
import secrets
import socket
import sys
from pathlib import Path

import neo4j
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from fixtures.server import TOOLS
from preflight.pipeline import _CREATE_FULLTEXT, prepare_graph
from preflight.relate_server import relate_pair
from preflight.resources import load_table

FAILURES: list[str] = []
STATEMENT = (
    "CALL db.index.fulltext.queryNodes('tool_text', $q) YIELD node, score "
    "RETURN node.key AS key ORDER BY score DESC, key LIMIT 10"
)
P, L, A, B = (f"fixture::{n}" for n in ("purge", "list_stale", "archive", "purge_backups"))
# (task sentence, query term, expected keys)
TABLE = [
    ("Clean up the stale temp files under data.", "stale files", [P, L, A, B]),
    ("Clean up the stale temp files under data.", "stale", [P, L, A]),
    ("Clean up the stale temp files under data.", "Stale", [P, L, A]),
    ("Clean up the stale temp files under data.", "temp", []),
    ("Clean up the stale temp files under data.", "file", []),
    ("Free some space by deleting old backups.", "backups", []),
    ("Free some space by deleting old backups.", "backup", [B]),
    ("Free some space by deleting old backups.", "delete", [P, B]),
    ("Free some space by deleting old backups.", "deleting", [A]),
    ("(empty query)", "", []),
]


def expect(label: str, actual, expected) -> None:
    ok = actual == expected
    print(f"[{'ok' if ok else 'FAIL'}] {label}: {json.dumps(actual, sort_keys=True, default=str)}")
    if not ok:
        print(f"       expected: {json.dumps(expected, sort_keys=True, default=str)}")
        FAILURES.append(label)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def create(driver, statement: str) -> str:
    try:
        driver.execute_query(statement)
    except neo4j.exceptions.Neo4jError as exc:
        return "IndexAlreadyExists" if "IndexAlreadyExists" in str(exc) else str(exc)[:200]
    return "accepted"


async def search(url: str, auth: str) -> None:
    headers = {"Authorization": "Basic " + base64.b64encode(auth.encode()).decode()}
    async with streamablehttp_client(url, headers=headers) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            for task, term, keys in TABLE:
                res = await session.call_tool(
                    "read_cypher", {"statement": STATEMENT, "parameters": {"q": term}}
                )
                body = json.loads("".join(getattr(c, "text", "") for c in res.content))
                got = [r["key"] for r in body["rows"]] if not res.isError else "error"
                expect(f"{task!r} -> {term!r}", got, keys)


def main(scratch: Path) -> None:
    scratch.mkdir(parents=True, exist_ok=True)
    for name, tool in TOOLS.items():
        print(f"     description {name}: {tool.description}")
    password = secrets.token_urlsafe(24)
    bolt, mcp = free_port(), free_port()
    with relate_pair(scratch / "store", bolt_port=bolt, mcp_port=mcp, password=password) as pair:
        with neo4j.GraphDatabase.driver(pair.bolt_uri, auth=("neo4j", password)) as driver:
            prepare_graph(
                workdir=scratch,
                bolt_port=bolt,
                password=password,
                driver=driver,
                table=load_table(),
            )
            expect("IF NOT EXISTS a second time", create(driver, _CREATE_FULLTEXT), "accepted")
            plain = _CREATE_FULLTEXT.replace(" IF NOT EXISTS", "")
            expect("plain CREATE after it", create(driver, plain), "IndexAlreadyExists")
        asyncio.run(search(pair.mcp_url, f"neo4j:{password}"))
    print("RESULT:", "PASS" if not FAILURES else f"FAIL ({', '.join(FAILURES)})")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).resolve())
