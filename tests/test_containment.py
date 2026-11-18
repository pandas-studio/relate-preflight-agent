"""Containment writer and the one-row target read against a real Relate writer + toolgraph.

Each test starts from ``reset`` -> ``init-schema`` -> ``crawl`` (the spike's
two-tool fixture server) -> ``ingest-manifest`` on one shared server.
"""

from __future__ import annotations

import copy
import json
import secrets
import subprocess
import sys

import neo4j
import pytest
import yaml

from preflight import containment
from preflight.containment import (
    ContainmentError,
    TargetFacts,
    read_target,
    write_containment,
)
from preflight.paths import REPO
from preflight.relate_server import relate_writer
from preflight.resources import CONTAINMENT_DEPTH, load_table, parse_table
from preflight.toolgraph_env import toolgraph_argv, toolgraph_env
from tests.conftest import free_port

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
        {"agent": "cleanup-agent", "tool": PURGE, "granted_by": "t"},
        {"agent": "cleanup-agent", "tool": ARCHIVE, "granted_by": "t"},
    ],
    "data_access": [
        {"tool": PURGE, "resource": U + "root", "mode": "WRITES"},
        {"tool": ARCHIVE, "resource": U + "root", "mode": "WRITES"},
    ],
    "governed_by": {U + "data-protected": ["protected-deny"], U + "backups": ["backups-deny"]},
}
DENY_PROTECTED = {"at": U + "data-protected", "policy": "protected-deny"}
DENY_BACKUPS = {"at": U + "backups", "policy": "backups-deny"}


class Graph:
    def __init__(self, workdir, bolt_port, password):
        self.workdir = workdir
        self.env = toolgraph_env(bolt_port=bolt_port, password=password)
        self.driver = neo4j.GraphDatabase.driver(
            f"bolt://127.0.0.1:{bolt_port}", auth=("neo4j", password)
        )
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
        (workdir / "servers.yaml").write_text(yaml.safe_dump(servers))

    def tg(self, *args):
        done = subprocess.run(
            toolgraph_argv(*args), env=self.env, cwd=self.workdir, capture_output=True, text=True
        )
        assert done.returncode == 0, (args, done.stdout[-1500:], done.stderr[-1500:])
        return done.stdout

    def ingest(self, governance=GOVERNANCE, name="governance.yaml"):
        (self.workdir / name).write_text(yaml.safe_dump(governance))
        self.tg("ingest-manifest", "--governance", name)

    def fresh(self, governance=GOVERNANCE):
        self.tg("reset", "--yes")
        self.tg("init-schema")
        self.tg("crawl", "--servers", "servers.yaml")
        self.ingest(governance)

    def rows(self, statement, **params):
        with self.driver.session() as s:
            return [dict(r) for r in s.run(statement, params)]

    def count_contains(self):
        return self.rows("MATCH ()-[c:CONTAINS]->() RETURN count(c) AS n")[0]["n"]

    def write(self, table):
        with self.driver.session() as s:
            return write_containment(s, table)

    def read(self, table, rid):
        with self.driver.session() as s:
            return read_target(s, table, rid)

    def snapshot(self):
        """Every node (labels, properties) and relationship, as sorted text rows."""
        nodes = self.rows("MATCH (n) RETURN labels(n) AS l, properties(n) AS p")
        rels = self.rows(
            "MATCH (a)-[r]->(b) RETURN labels(a) AS la, properties(a) AS pa, type(r) AS t, "
            "properties(r) AS pr, labels(b) AS lb, properties(b) AS pb"
        )
        return (
            sorted(json.dumps(n, sort_keys=True, default=str) for n in nodes),
            sorted(json.dumps(r, sort_keys=True, default=str) for r in rels),
        )


pytestmark = pytest.mark.relate


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    root = tmp_path_factory.mktemp("containment")
    password = secrets.token_urlsafe(24)
    port = free_port()
    with relate_writer(root / "store", bolt_port=port, password=password):
        graph = Graph(root, port, password)
        yield graph
        graph.driver.close()


@pytest.fixture
def graph(server):
    server.fresh()
    return server


@pytest.fixture(scope="module")
def table():
    return load_table()


def subtable(table, drop):
    return parse_table(
        {
            "resources": [
                {"id": r.id, "parent": r.parent, "kind": r.kind}
                for r in table.resources.values()
                if r.id not in drop
            ]
        }
    )


def facts(fresh=True, found=True, up=(), down=()):
    return TargetFacts(fresh, found, tuple(up), tuple(down))


# id -> expected facts on the repo table with GOVERNANCE. Descendant DENY is
# always reported; the gate uses it only for recursive parameters.
ORACLE = [
    ("root", facts(down=[DENY_BACKUPS, DENY_PROTECTED])),
    ("data", facts(down=[DENY_PROTECTED])),
    ("data-tmp", facts()),
    ("tmp-1", facts()),
    ("data-protected", facts(up=[DENY_PROTECTED])),
    ("prot-1", facts(up=[DENY_PROTECTED])),
    ("backups", facts(up=[DENY_BACKUPS])),
    ("backup-1", facts(up=[DENY_BACKUPS])),
    ("scratch", facts()),
    ("scratch-1", facts()),
]


def test_target_oracle(graph, table):
    summary = graph.write(table)
    assert summary["contains"] == len(table.resources) - 1
    assert summary["table_digest"] == table.digest
    assert graph.count_contains() == len(table.resources) - 1
    assert [(rid, graph.read(table, rid)) for rid, _ in ORACLE] == ORACLE


def test_not_fresh_before_write_and_after_reset(graph, table):
    assert graph.read(table, "tmp-1") == facts(fresh=False, found=False)
    graph.write(table)
    assert graph.read(table, "tmp-1").fresh is True
    graph.tg("reset", "--yes")
    assert graph.count_contains() == 0
    assert graph.read(table, "prot-1") == facts(fresh=False, found=False)


def test_crawl_and_same_manifest_reingest_keep_it_fresh(graph, table):
    graph.write(table)
    graph.tg("crawl", "--servers", "servers.yaml")
    graph.ingest()
    assert graph.count_contains() == len(table.resources) - 1
    assert graph.read(table, "prot-1") == facts(up=[DENY_PROTECTED])
    assert "HEALTHY" in graph.tg("doctor")


def test_changed_governance_reingest_is_stale_until_rewritten(graph, table):
    graph.write(table)
    changed = copy.deepcopy(GOVERNANCE)
    changed["governed_by"][U + "tmp-1"] = ["protected-deny"]
    graph.ingest(changed)
    assert graph.read(table, "tmp-1") == facts(
        fresh=False, up=[{"at": U + "tmp-1", "policy": "protected-deny"}]
    )
    graph.write(table)
    assert graph.read(table, "tmp-1").fresh is True


def test_other_table_digest_is_not_fresh(graph, table):
    graph.write(table)
    assert graph.read(subtable(table, ("scratch-1",)), "tmp-1").fresh is False


def test_rewrite_with_smaller_table_drops_edges_and_nodes(graph, table):
    graph.write(table)
    smaller = subtable(table, ("scratch", "scratch-1"))
    graph.write(smaller)
    assert graph.count_contains() == len(smaller.resources) - 1
    left = graph.rows(
        "MATCH (r:Resource) WHERE r.uri IN $u RETURN count(r) AS n",
        u=[U + "scratch", U + "scratch-1"],
    )
    assert left == [{"n": 0}]
    assert graph.read(smaller, "data") == facts(down=[DENY_PROTECTED])


def test_two_state_nodes_are_not_fresh(graph, table):
    graph.write(table)
    graph.rows("CREATE (:ContainmentState {id:'demo'}) RETURN 1 AS ok")
    assert graph.read(table, "tmp-1").fresh is False


@pytest.mark.parametrize(
    ("drift", "target"),
    [
        # a removed edge hides the DENY below data
        ("MATCH (:Resource {uri:$a})-[c:CONTAINS]->(:Resource {uri:$b}) DELETE c", "data"),
        # a removed edge hides the DENY above prot-1
        ("MATCH (:Resource {uri:$b})-[c:CONTAINS]->(:Resource {uri:$c}) DELETE c", "prot-1"),
        # an extra parent, far from the target
        ("MATCH (x:Resource {uri:$s}), (y:Resource {uri:$t}) CREATE (x)-[:CONTAINS]->(y)", "tmp-1"),
        # an extra child
        (
            "MATCH (x:Resource {uri:$s}), (y:Resource {uri:$c}) CREATE (x)-[:CONTAINS]->(y)",
            "scratch",
        ),
        # an edge from a node that is not a Resource
        ("MATCH (y:Resource {uri:$t}) CREATE (:Other)-[:CONTAINS]->(y)", "data-tmp"),
        # the target node itself is gone
        ("MATCH (r:Resource {uri:$t}) DETACH DELETE r", "data-tmp"),
        # Codex C3 R3: a relabelled node keeps its URI and edges but leaves the
        # Resource-only DENY reads, hiding the DENY below data and above prot-1
        ("MATCH (r:Resource {uri:$b}) REMOVE r:Resource", "data"),
        ("MATCH (r:Resource {uri:$b}) REMOVE r:Resource", "prot-1"),
    ],
)
def test_tree_drift_reads_as_not_fresh(graph, table, drift, target):
    graph.write(table)
    assert graph.read(table, target).fresh is True
    graph.rows(
        drift + " RETURN 1 AS ok",
        a=U + "data",
        b=U + "data-protected",
        c=U + "prot-1",
        s=U + "scratch",
        t=U + "data-tmp",
    )
    assert graph.read(table, target).fresh is False


def test_drift_beyond_the_query_bound_reads_as_not_fresh(graph, table):
    """Codex C3 R2: a table at the depth limit plus an edge backups -> root puts a
    DENY 17 hops above s16, out of reach of the bounded reads."""
    chain = [{"id": r.id, "parent": r.parent, "kind": r.kind} for r in table.resources.values()]
    for i in range(1, CONTAINMENT_DEPTH + 1):
        chain.append({"id": f"s{i}", "parent": "root" if i == 1 else f"s{i - 1}", "kind": "scope"})
    deep = parse_table({"resources": chain})
    graph.write(deep)
    assert graph.read(deep, f"s{CONTAINMENT_DEPTH}") == facts()
    graph.rows(
        "MATCH (x:Resource {uri:$x}), (y:Resource {uri:$y}) CREATE (x)-[:CONTAINS]->(y) "
        "RETURN 1 AS ok",
        x=U + "backups",
        y=U + "root",
    )
    assert graph.read(deep, f"s{CONTAINMENT_DEPTH}") == facts(fresh=False)


def test_missing_root_of_a_single_entry_table_reads_as_not_fresh(server):
    """Codex C3 R2: with no edges at all, only `found` can tell the node is gone."""
    single = parse_table({"resources": [{"id": "root", "parent": None, "kind": "scope"}]})
    server.fresh(
        {
            "agents": ["cleanup-agent"],
            "grants": [{"agent": "cleanup-agent", "tool": ARCHIVE, "granted_by": "t"}],
            "data_access": [{"tool": ARCHIVE, "resource": U + "root", "mode": "WRITES"}],
        }
    )
    server.write(single)
    assert server.read(single, "root") == facts()
    server.rows("MATCH (r:Resource {uri:$u}) DETACH DELETE r RETURN 1 AS ok", u=U + "root")
    assert server.read(single, "root") == facts(fresh=False, found=False)


@pytest.mark.parametrize("typo", [U + "data-prot", "demo://resources/data-protected"])
def test_governance_outside_the_table_is_refused(graph, table, typo):
    graph.write(table)
    bad = copy.deepcopy(GOVERNANCE)
    bad["governed_by"] = {typo: ["protected-deny"], U + "backups": ["backups-deny"]}
    graph.ingest(bad, name="bad.yaml")
    before = graph.snapshot()
    with pytest.raises(ContainmentError, match="outside the table"):
        graph.write(table)
    assert graph.snapshot() == before


def test_failure_after_destructive_statements_rolls_everything_back(graph, table, monkeypatch):
    graph.write(table)
    before = graph.snapshot()
    assert len(before[0]) > len(table.resources) and len(before[1]) >= len(table.resources) - 1
    monkeypatch.setattr(containment, "_WRITE_STATE", "THIS IS NOT CYPHER")
    with pytest.raises(neo4j.exceptions.Neo4jError):
        graph.write(subtable(table, ("scratch", "scratch-1")))
    after = graph.snapshot()
    assert after == before
    assert graph.read(table, "prot-1") == facts(up=[DENY_PROTECTED])


def test_no_governance_digest_is_refused(server, table):
    server.tg("reset", "--yes")
    server.tg("init-schema")
    with pytest.raises(ContainmentError, match="no governance digest"):
        server.write(table)
    assert server.count_contains() == 0
