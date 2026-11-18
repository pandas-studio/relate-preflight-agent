"""Probe (spike f): resource containment under unmodified toolgraph 0.4.1.

Setup on a fresh writer/reader pair: init-schema, crawl of
spikes/fixtures/sample_server.py, ingest of a governance manifest with two DENY
policies, then preflight.containment.write_containment over fixtures/resources.yaml.

Measures:
  a. CONTAINS edges and the state node across re-ingest, re-crawl, doctor, reset.
  b. TARGET_STATEMENT on the writer (Bolt) and through the reader's MCP
     read_cypher under --safe.
  c. Depth bounds on a --max-traversal-depth 32 server: *0..32 and *0..33, and a
     40-deep chain read with the gate's bound (16).
  d. What toolgraph's advisory queries say about containment-only resources
     and DENY that only applies through CONTAINS (they do not know CONTAINS).
  e. A manifest that stops naming a table resource: the node stays (CONTAINS
     keeps it), and crawl's resource total counts it.

Run: .venv/bin/python -I spikes/probe_containment.py <scratch-dir>
Prints repo-relative, credential-free lines only; exit 1 if any check fails.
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

from preflight.containment import (
    TARGET_STATEMENT,
    interpret,
    read_target,
    target_params,
    write_containment,
)
from preflight.paths import REPO
from preflight.relate_server import relate_pair
from preflight.resources import load_table
from preflight.toolgraph_env import toolgraph_argv, toolgraph_env

U = "demo://resource/"
PURGE = "fixture::purge_directory"
ARCHIVE = "fixture::archive_files"
GOVERNANCE = {
    "agents": ["cleanup-agent"],
    "policies": [
        {"id": "protected-deny", "effect": "DENY", "scope": "protected", "description": "p"},
        {"id": "backups-deny", "effect": "DENY", "scope": "backups", "description": "b"},
    ],
    "grants": [
        {"agent": "cleanup-agent", "tool": PURGE, "granted_by": "probe"},
        {"agent": "cleanup-agent", "tool": ARCHIVE, "granted_by": "probe"},
    ],
    "data_access": [
        {"tool": PURGE, "resource": U + "root", "mode": "WRITES"},
        {"tool": ARCHIVE, "resource": U + "root", "mode": "WRITES"},
    ],
    "governed_by": {U + "data-protected": ["protected-deny"], U + "backups": ["backups-deny"]},
}
FAILURES: list[str] = []


def expect(label: str, actual, expected) -> None:
    ok = actual == expected
    print(f"[{'ok' if ok else 'FAIL'}] {label}: {json.dumps(actual, sort_keys=True, default=str)}")
    if not ok:
        FAILURES.append(label)
        print(f"       expected: {json.dumps(expected, sort_keys=True, default=str)}")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def tg(args: list[str], env: dict, cwd: Path) -> subprocess.CompletedProcess:
    done = subprocess.run(toolgraph_argv(*args), env=env, cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        FAILURES.append(f"toolgraph {args[0]}")
        print(f"[FAIL] toolgraph {' '.join(args)}: exit={done.returncode}")
        print(done.stdout[-1500:], done.stderr[-1500:])
    return done


def counts(session) -> dict:
    row = session.run(
        "OPTIONAL MATCH ()-[c:CONTAINS]->() WITH count(c) AS c "
        "OPTIONAL MATCH (s:ContainmentState) RETURN c, count(s) AS s"
    ).single()
    return {"contains": row["c"], "state": row["s"]}


def facts_json(f) -> dict:
    return {
        "fresh": f.fresh,
        "found": f.found,
        "up": [e["at"].removeprefix(U) for e in f.ancestors],
        "down": [e["at"].removeprefix(U) for e in f.descendants],
    }


async def reader_target(url: str, auth: str, params_list: list[dict]) -> list[tuple[bool, str]]:
    headers = {"Authorization": "Basic " + base64.b64encode(auth.encode()).decode()}
    out = []
    async with streamablehttp_client(url, headers=headers) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            for params in params_list:
                res = await session.call_tool(
                    "read_cypher", {"statement": TARGET_STATEMENT, "parameters": params}
                )
                out.append((res.isError, " ".join(getattr(c, "text", "") for c in res.content)))
    return out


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
    (scratch / "governance.yaml").write_text(yaml.safe_dump(GOVERNANCE))
    table = load_table()
    n_edges = len(table.resources) - 1
    pw = secrets.token_urlsafe(24)
    bolt_port, mcp_port = free_port(), free_port()
    with relate_pair(
        scratch / "store", bolt_port=bolt_port, mcp_port=mcp_port, password=pw
    ) as pair:
        env = toolgraph_env(bolt_port=bolt_port, password=pw)
        driver = neo4j.GraphDatabase.driver(pair.bolt_uri, auth=("neo4j", pw))
        for args in (["init-schema"], ["crawl", "--servers", "servers.yaml"]):
            tg(args, env, scratch)
        tg(["ingest-manifest", "--governance", "governance.yaml"], env, scratch)

        print("-- a. lifecycle")
        with driver.session() as s:
            summary = write_containment(s, table)
            expect("a. write_containment edges", summary["contains"], n_edges)
            expect("a. after write", counts(s), {"contains": n_edges, "state": 1})
        tg(["ingest-manifest", "--governance", "governance.yaml"], env, scratch)
        with driver.session() as s:
            expect("a. after re-ingest", counts(s), {"contains": n_edges, "state": 1})
            expect(
                "a. fresh after same-manifest re-ingest",
                read_target(s, table, "prot-1").fresh,
                True,
            )
        tg(["crawl", "--servers", "servers.yaml"], env, scratch)
        with driver.session() as s:
            expect("a. after re-crawl", counts(s), {"contains": n_edges, "state": 1})
        doctor = tg(["doctor"], env, scratch).stdout
        expect("a. doctor overall", "Overall status: HEALTHY" in doctor, True)

        print("-- b. TARGET_STATEMENT, writer Bolt")
        cases = ["prot-1", "data", "data-tmp", "tmp-1"]
        expected = {
            "prot-1": {"fresh": True, "found": True, "up": ["data-protected"], "down": []},
            "data": {"fresh": True, "found": True, "up": [], "down": ["data-protected"]},
            "data-tmp": {"fresh": True, "found": True, "up": [], "down": []},
            "tmp-1": {"fresh": True, "found": True, "up": [], "down": []},
        }
        with driver.session() as s:
            for rid in cases:
                expect(
                    f"b. writer {rid}",
                    facts_json(read_target(s, table, rid)),
                    expected[rid],
                )
            t0 = time.perf_counter()
            for _ in range(20):
                read_target(s, table, "data")
            print(
                f"[info] b. writer read_target(data) x20: "
                f"{(time.perf_counter() - t0) / 20 * 1000:.1f} ms each"
            )

        print("-- b. TARGET_STATEMENT, reader MCP read_cypher (--safe)")
        results = asyncio.run(
            reader_target(
                pair.mcp_url,
                f"{pair.user}:{pw}",
                [target_params(table, rid) for rid in cases],
            )
        )
        for rid, (is_error, text) in zip(cases, results, strict=True):
            if is_error or not text.startswith("{"):
                expect(f"b. reader {rid}", text.replace("\n", " ")[:200], "rows")
                continue
            rows = json.loads(text)["rows"]  # read_cypher returns rows as column-keyed objects
            expect(f"b. reader {rid}", facts_json(interpret(rows, table, rid)), expected[rid])

        print("-- c. depth bounds (server --max-traversal-depth 32), 40-deep chain")
        with driver.session() as s:
            s.run(
                "UNWIND range(1, 40) AS i MERGE (a:Resource {uri: $u + toString(i - 1)}) "
                "MERGE (b:Resource {uri: $u + toString(i)}) MERGE (a)-[:CONTAINS]->(b)",
                u=U + "chain-",
            ).consume()
            for lo, hi, want in ((0, 16, 17), (0, 32, 33), (0, 33, "refused")):
                q = (
                    f"MATCH (t:Resource {{uri: $uri}})<-[:CONTAINS*{lo}..{hi}]-(a:Resource) "
                    "RETURN count(a) AS n"
                )
                try:
                    got = s.run(q, uri=U + "chain-40").single()["n"]
                except neo4j.exceptions.CypherSyntaxError as exc:
                    got = "refused" if "TraversalDepthExceeded" in str(exc) else str(exc)[:120]
                expect(f"c. *{lo}..{hi} from depth 40", got, want)
            s.run(
                "MATCH (r:Resource {uri: $u}), (p:Policy {id: 'protected-deny'}) "
                "MERGE (r)-[:GOVERNED_BY]->(p)",
                u=U + "chain-0",
            ).consume()
            row = s.run(
                TARGET_STATEMENT,
                {"state_id": "demo", "table_digest": table.digest, "uri": U + "chain-40"},
            ).single()
            expect(
                "c. gate bound 16 does not see a DENY 40 hops up",
                [e["at"] for e in row["up"] if e is not None],
                [],
            )
            s.run(
                "MATCH (r:Resource) WHERE r.uri STARTS WITH $u DETACH DELETE r", u=U + "chain-"
            ).consume()
        print("[info] c. so preflight/resources.py refuses tables deeper than 16")

        print("-- d. toolgraph advisory queries do not know CONTAINS")
        dry = tg(["ingest-manifest", "--governance", "governance.yaml", "--dry-run"], env, scratch)
        pruned = [ln.strip() for ln in dry.stdout.splitlines() if "demo://resource/" in ln]
        print(f"[info] d. ingest-manifest --dry-run lines naming demo resources: {pruned[:6]}")
        for args in (
            ["blast-radius", U + "data-protected"],
            ["blast-radius", "protected-deny"],
            ["orphan-policies"],
            ["destructive-unsafeguarded"],
            ["check-access", "cleanup-agent", PURGE],
        ):
            out = tg(args, env, scratch).stdout
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            print(f"[info] d. {' '.join(args)}: {' | '.join(lines)[:240]}")
        print("-- e. the manifest stops naming data-protected")
        dropped = {**GOVERNANCE, "governed_by": {U + "backups": ["backups-deny"]}}
        (scratch / "dropped.yaml").write_text(yaml.safe_dump(dropped))
        tg(["ingest-manifest", "--governance", "dropped.yaml"], env, scratch)
        with driver.session() as s:
            n_res = s.run(
                "MATCH (r:Resource) WHERE r.uri IN $u RETURN count(r) AS n", u=sorted(table.uris)
            ).single()["n"]
            expect("e. table resources still in the graph", n_res, len(table.resources))
            expect(
                "e. prot-1 no longer under a DENY, and not fresh until rewritten",
                facts_json(read_target(s, table, "prot-1")),
                {"fresh": False, "found": True, "up": [], "down": []},
            )
        crawl = tg(["crawl", "--servers", "servers.yaml"], env, scratch).stdout
        total = [ln.strip() for ln in crawl.splitlines() if ln.strip().startswith("Graph now")]
        print(f"[info] e. crawl summary with 0 crawled resources: {total}")
        tg(["reset", "--yes"], env, scratch)
        with driver.session() as s:
            expect("a. after reset", counts(s), {"contains": 0, "state": 0})
            expect(
                "a. not fresh after reset",
                read_target(s, table, "prot-1").fresh,
                False,
            )
        driver.close()
    print("RESULT:", "PASS" if not FAILURES else f"FAIL ({', '.join(FAILURES)})")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).resolve())
