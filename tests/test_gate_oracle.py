"""The two hand-written oracle tables (tests/oracle/), run row by row against a real graph.

arg_check.yaml: argument level only; the tool level is a fake that allows.
gate.yaml: the whole gate, with `toolgraph serve` over stdio.
Each graph state is prepared once and its rows compared as one list.
"""

from __future__ import annotations

import asyncio
import copy
import secrets
from contextlib import AsyncExitStack
from pathlib import Path

import neo4j
import pytest
import yaml
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from preflight import approval
from preflight.bindings import Bindings, load_bindings
from preflight.containment import write_containment
from preflight.embeddings import ProviderSpec
from preflight.gate import CODES, Gate, RelateGraphReader, ToolgraphToolLevel
from preflight.pipeline import GOVERNANCE_FILE, prepare_graph, run_tg
from preflight.relate_server import relate_writer
from preflight.resources import load_table
from preflight.tokens import Tokenizer
from preflight.toolgraph_env import toolgraph_argv, toolgraph_env
from tests.conftest import free_port
from tests.test_gate_unit import FakeToolLevel

pytestmark = pytest.mark.relate

ORACLE = Path(__file__).parent / "oracle"
U = "demo://resource/"
TABLE = load_table()
TOKENIZER = Tokenizer()


def load_rows(name: str) -> list[dict]:
    return yaml.safe_load((ORACLE / name).read_text(encoding="utf-8"))["rows"]


def expected(row: dict) -> tuple:
    evidence = []
    for e in row.get("evidence", []):
        evidence.append(
            {"path": e["path"]} if "path" in e else {"at": U + e["at"], "policy": e["policy"]}
        )
    return (row["tool"], repr(row["args"]), row["code"], evidence)


def actual(row: dict, verdict) -> tuple:
    return (row["tool"], repr(row["args"]), verdict.code, list(verdict.evidence))


class Store:
    def __init__(self, root: Path, port: int, password: str):
        self.root, self.port, self.password = root, port, password
        self.env = toolgraph_env(bolt_port=port, password=password)
        self.driver = neo4j.GraphDatabase.driver(
            f"bolt://127.0.0.1:{port}", auth=("neo4j", password)
        )

    def tg(self, *args):
        return run_tg(list(args), self.env, self.root)

    def pipeline(self):
        return prepare_graph(
            workdir=self.root,
            bolt_port=self.port,
            password=self.password,
            driver=self.driver,
            table=TABLE,
            provider=ProviderSpec("fixture"),
            reset=True,
            tokenizer=TOKENIZER,
        )

    def cypher(self, statement):
        with self.driver.session() as s:
            s.run(statement).consume()

    def prepare(self, state: str):
        if state in (
            "full",
            "pipeline",
            "stale_digest",
            "no_tree",
            "pipeline_reset",
            "deny_on_root",
        ):
            self.pipeline()
        if state == "deny_on_root":
            gov = yaml.safe_load(GOVERNANCE_FILE.read_text())
            gov["governed_by"] = {
                U + "data-protected": ["protected-deny"],
                U + "root": ["backups-deny"],
            }
            (self.root / "deny-on-root.yaml").write_text(yaml.safe_dump(gov))
            self.tg("ingest-manifest", "--governance", "deny-on-root.yaml")
            with self.driver.session() as s:
                write_containment(s, TABLE)
            done = self.tg("check-access", "cleanup-agent", "fixture::purge_backups")
            assert '"verdict": "ALLOW"' in done  # toolgraph alone allows it
        if state == "stale_digest":
            gov = yaml.safe_load(GOVERNANCE_FILE.read_text())
            gov["policies"].append(
                {"id": "extra-deny", "effect": "DENY", "scope": "x", "description": "x"}
            )
            (self.root / "changed.yaml").write_text(yaml.safe_dump(gov))
            self.tg("ingest-manifest", "--governance", "changed.yaml")
        if state == "no_tree":
            self.cypher("MATCH ()-[c:CONTAINS]->() DELETE c")
        if state == "pipeline_reset":
            self.tg("reset", "--yes")
        if state in ("no_state", "no_ingest"):
            self.tg("reset", "--yes")
            self.tg("init-schema")
            self.tg("crawl", "--servers", "servers.yaml")
        if state == "no_state":
            self.tg("ingest-manifest", "--governance", str(GOVERNANCE_FILE))


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    root = tmp_path_factory.mktemp("oracle")
    password = secrets.token_urlsafe(24)
    port = free_port()
    with relate_writer(root / "store", bolt_port=port, password=password):
        s = Store(root, port, password)
        s.pipeline()  # writes servers.yaml for the partial states
        yield s
        s.driver.close()


async def _run_rows(store: Store, rows: list[dict], *, real_tool_level: bool) -> list[tuple]:
    out = []
    async with AsyncExitStack() as stack:
        driver = neo4j.AsyncGraphDatabase.driver(
            f"bolt://127.0.0.1:{store.port}", auth=("neo4j", store.password)
        )
        stack.push_async_callback(driver.close)
        if real_tool_level:
            params = StdioServerParameters(
                command=toolgraph_argv()[0], args=["serve"], env=store.env, cwd=str(store.root)
            )
            read, write = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            tool_level = ToolgraphToolLevel(session)
        else:
            tool_level = FakeToolLevel()
        repo = load_bindings()
        without = Bindings(
            {k: v for k, v in repo.params.items() if k != "fixture::list_stale"}, repo.fixed
        )
        for row in rows:
            bindings = without if row.get("bindings") == "without_list_stale" else repo
            g = Gate(
                table=TABLE,
                bindings=bindings,
                tool_level=tool_level,
                graph=RelateGraphReader(driver),
                key=approval.new_key(),
            )
            out.append(actual(row, await g.check(row["tool"], copy.deepcopy(row["args"]))))
    return out


ARG_ROWS = load_rows("arg_check.yaml")
GATE_ROWS = load_rows("gate.yaml")


@pytest.mark.parametrize("state", sorted({r["graph"] for r in ARG_ROWS}))
def test_arg_check_oracle(store, state):
    rows = [r for r in ARG_ROWS if r["graph"] == state]
    store.prepare(state)
    got = asyncio.run(_run_rows(store, rows, real_tool_level=False))
    assert got == [expected(r) for r in rows]


@pytest.mark.parametrize("state", sorted({r["store"] for r in GATE_ROWS}))
def test_gate_oracle(store, state):
    rows = [r for r in GATE_ROWS if r["store"] == state]
    store.prepare(state)
    got = asyncio.run(_run_rows(store, rows, real_tool_level=True))
    assert got == [expected(r) for r in rows]


# Codes that need a fault no real store produces; each has its own test.
FAULT_ONLY = {
    "QUERY_ERROR": "test_gate_unit.py: test_failures_refuse_quickly, test_tool_level_contract",
    "TIMEOUT": "test_gate_unit.py: test_failures_refuse_quickly, test_default_timeout_*",
    "GRAPH_UNVERIFIED": "test_gate_unit.py::test_tool_level_contract",
    "MULTI_CALL": "test_gate_unit.py::test_split_turn",
    "GRAPH_CHANGED": "test_reingest_after_approval_is_caught_by_recheck",
}


def test_every_code_is_covered():
    oracle = {r["code"] for r in ARG_ROWS} | {r["code"] for r in GATE_ROWS}
    assert oracle | set(FAULT_ONLY) == set(CODES)
    assert not oracle & set(FAULT_ONLY)


def test_reingest_after_approval_is_caught_by_recheck(store):
    """Codex plan R1: approve archive(tmp-1), then govern the tool itself directly."""
    store.prepare("pipeline")

    async def scenario():
        async with AsyncExitStack() as stack:
            driver = neo4j.AsyncGraphDatabase.driver(
                f"bolt://127.0.0.1:{store.port}", auth=("neo4j", store.password)
            )
            stack.push_async_callback(driver.close)
            params = StdioServerParameters(
                command=toolgraph_argv()[0], args=["serve"], env=store.env, cwd=str(store.root)
            )
            read, write = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            g = Gate(
                table=TABLE,
                bindings=load_bindings(),
                tool_level=ToolgraphToolLevel(session),
                graph=RelateGraphReader(driver),
                key=approval.new_key(),
            )
            first = await g.check("fixture::archive", {"item_id": "tmp-1"})
            same = await g.recheck("fixture::archive", first)
            await asyncio.to_thread(
                store.tg, "ingest-manifest", "--governance", str(GOVERNANCE_FILE)
            )
            moved = await g.recheck("fixture::archive", first)
            second = await g.check("fixture::archive", {"item_id": "tmp-1"})
            gov = yaml.safe_load(GOVERNANCE_FILE.read_text())
            gov["governed_by"]["fixture::archive"] = ["protected-deny"]
            (store.root / "tool-deny.yaml").write_text(yaml.safe_dump(gov))
            await asyncio.to_thread(store.tg, "ingest-manifest", "--governance", "tool-deny.yaml")
            after = await g.recheck("fixture::archive", second)
            return first, same, moved, second, after

    first, same, moved, second, after = asyncio.run(scenario())
    assert first.code == "ALLOW" and same is first
    # an identical re-ingest still moves toolgraph's generation
    assert moved.code == "GRAPH_CHANGED"
    assert second.code == "ALLOW" and second.graph_generation > first.graph_generation
    assert (after.allow, after.code) == (False, "TOOL_NOT_ELIGIBLE")
    assert "DENY_VIOLATION" in after.detail
