"""Probe: re-measure the earlier Relate facts on the writer/reader pair.

1. Bolt identity: server agent and negotiated protocol version on the writer.
2. READ access mode is not enforced on Bolt: a write in a READ-mode session and
   inside execute_read, with the node count before and after.
3. The reader's MCP read_cypher answers a bounded read (positive control) and
   refuses five write shapes with the read-only gate's message; the Probe
   nodes with their properties and the index definitions (SHOW INDEXES) are
   identical before and after.
4. A full-text index created over Bolt survives toolgraph init-schema and
   reset --yes, and a re-crawl after reset is searchable through it.

Run: .venv/bin/python -I spikes/probe_remeasure.py <scratch-dir>
Exit 0 only if every expectation holds.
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
import yaml
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from preflight.paths import REPO
from preflight.relate_server import relate_pair
from preflight.toolgraph_env import toolgraph_argv, toolgraph_env

FAILURES: list[str] = []
FT_QUERY = (
    "CALL db.index.fulltext.queryNodes('tool_text', $q) YIELD node "
    "RETURN node.key AS key ORDER BY key LIMIT 10"
)
WRITES = [
    ("CREATE", "CREATE (:Probe {v: 99})"),
    ("DETACH DELETE", "MATCH (p:Probe) DETACH DELETE p"),
    ("CREATE INDEX", "CREATE INDEX probe_v FOR (p:Probe) ON (p.v)"),
    ("SET ... RETURN", "MATCH (p:Probe) SET p.v = 7 RETURN p.v AS v LIMIT 1"),
    ("CALL { CREATE }", "CALL { CREATE (:Probe {v: 98}) } RETURN 1 AS one"),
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


def count(driver, label: str = "Probe") -> int:
    records, _, _ = driver.execute_query(f"MATCH (n:{label}) RETURN count(n) AS c")
    return records[0]["c"]


REFUSAL = "Only MATCH queries are allowed for read-query"


def snapshot(driver) -> dict:
    nodes, _, _ = driver.execute_query(
        "MATCH (p:Probe) RETURN properties(p) AS props ORDER BY p.v LIMIT 1000"
    )
    indexes, _, _ = driver.execute_query(
        "SHOW INDEXES YIELD name, type, labelsOrTypes, properties "
        "RETURN name, type, labelsOrTypes, properties ORDER BY name"
    )
    return {"probe_nodes": [r["props"] for r in nodes], "indexes": [dict(r) for r in indexes]}


def index_names(driver) -> list[str]:
    return [i["name"] for i in snapshot(driver)["indexes"]]


def fulltext(driver, q: str):
    try:
        records, _, _ = driver.execute_query(FT_QUERY, q=q)
        return [r["key"] for r in records]
    except neo4j.exceptions.Neo4jError as exc:
        return f"error: {(exc.message or str(exc)).splitlines()[0][:100]}"


def tg(args: list[str], env: dict, cwd: Path) -> None:
    done = subprocess.run(toolgraph_argv(*args), env=env, cwd=cwd, capture_output=True, text=True)
    print(f"     toolgraph {' '.join(args)}: exit={done.returncode}")
    if done.returncode != 0:
        FAILURES.append(f"toolgraph {args[0]}")
        print(done.stdout[-1500:], done.stderr[-1500:])


async def reader_writes(url: str, auth: str) -> tuple[list, list[tuple[bool, str]]]:
    headers = {"Authorization": "Basic " + base64.b64encode(auth.encode()).decode()}
    out = []
    async with streamablehttp_client(url, headers=headers) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            control = await session.call_tool(
                "read_cypher",
                {"statement": "MATCH (p:Probe) RETURN p.v AS v ORDER BY v LIMIT 10"},
            )
            text = " ".join(getattr(c, "text", "") for c in control.content)
            control_rows = None if control.isError else json.loads(text).get("rows")
            for _, statement in WRITES:
                res = await session.call_tool("read_cypher", {"statement": statement})
                text = " ".join(getattr(c, "text", "") for c in res.content)
                out.append((res.isError, " ".join(text.split())[:120]))
    return control_rows, out


def main(scratch: Path) -> None:
    scratch.mkdir(parents=True, exist_ok=True)
    servers = {
        "servers": [
            {
                "name": "fixture",
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-I", str(REPO / "spikes" / "fixtures" / "sample_server.py")],
            }
        ]
    }
    (scratch / "servers.yaml").write_text(yaml.safe_dump(servers))
    pw = secrets.token_urlsafe(24)
    bolt_port, mcp_port = free_port(), free_port()
    with relate_pair(
        scratch / "store", bolt_port=bolt_port, mcp_port=mcp_port, password=pw
    ) as pair:
        env = toolgraph_env(bolt_port=bolt_port, password=pw)
        with neo4j.GraphDatabase.driver(pair.bolt_uri, auth=(pair.user, pw)) as driver:
            # 1. identity
            _, summary, _ = driver.execute_query("RETURN 1")
            expect("1. Bolt server agent", summary.server.agent, "Relate/1.1.0")
            expect("1. Bolt protocol version", tuple(summary.server.protocol_version), (5, 4))

            # 2. READ access mode
            with driver.session(default_access_mode=neo4j.READ_ACCESS) as s:
                s.run("CREATE (:Probe {v: 1})").consume()
            with driver.session() as s:
                s.execute_read(lambda tx: tx.run("CREATE (:Probe {v: 2})").consume())
            expect("2. writes accepted in READ mode (Probe count)", count(driver), 2)

            # 3. reader refuses write shapes
            time.sleep(0.2)
            before = snapshot(driver)
            control, results = asyncio.run(reader_writes(pair.mcp_url, f"{pair.user}:{pw}"))
            expect("3. positive control: bounded read rows", control, [{"v": 1}, {"v": 2}])
            for (label, _), (is_error, text) in zip(WRITES, results, strict=True):
                verdict = "refused" if is_error else "ACCEPTED"
                print(f"     reader read_cypher {label}: {verdict}: {text}")
            expect(
                "3. all five refused by the read-only gate",
                [(e, REFUSAL in t) for e, t in results],
                [(True, True)] * 5,
            )
            expect("3. Probe nodes and index definitions unchanged", snapshot(driver), before)
            probe_v = fulltext(driver, "x")  # warm-up; the index does not exist yet
            print(f"     full-text before index exists: {probe_v}")

            # 4. full-text index lifecycle
            tg(["init-schema"], env, scratch)
            tg(["crawl", "--servers", "servers.yaml"], env, scratch)
            driver.execute_query(
                "CREATE FULLTEXT INDEX tool_text FOR (t:Tool) ON EACH [t.description]"
            )
            expect(
                "4. full-text 'archive' after create",
                fulltext(driver, "archive"),
                ["fixture::archive_files"],
            )
            tg(["init-schema"], env, scratch)
            expect("4. after init-schema", fulltext(driver, "archive"), ["fixture::archive_files"])
            tg(["reset", "--yes"], env, scratch)
            expect(
                "4. tool_text still defined after reset", "tool_text" in index_names(driver), True
            )
            expect("4. after reset (no Tool nodes)", fulltext(driver, "archive"), [])
            tg(["init-schema"], env, scratch)
            tg(["crawl", "--servers", "servers.yaml"], env, scratch)
            expect(
                "4. after reset + re-crawl",
                fulltext(driver, "delete"),
                ["fixture::purge_directory"],
            )
    print("RESULT:", "PASS" if not FAILURES else f"FAIL ({', '.join(FAILURES)})")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).resolve())
