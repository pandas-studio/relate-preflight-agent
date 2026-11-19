"""The search index on a real Relate writer/reader pair: publish, the reader barrier, search cases.

The module store runs the demo pipeline (crawl of the real fixture server),
which ends by publishing the index once with the committed fixture provider.
Reads go through the reader's MCP ``read_cypher`` (``--read-only=live --safe``).
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import secrets
from contextlib import asynccontextmanager
from dataclasses import replace

import neo4j
import pytest
import yaml
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

from fixtures.server import TOOLS
from preflight.embeddings import FixtureProvider, ProviderSpec
from preflight.paths import DB_USER, REPO
from preflight.pipeline import prepare_graph
from preflight.relate_server import relate_pair, relate_writer
from preflight.resources import load_table
from preflight.search_index import (
    TEXT_INDEX,
    VECTOR_INDEX,
    SearchIndexError,
    _read,
    ensure_indexes,
    index_tools,
    search,
    search_fp,
    wait_visible,
)
from preflight.search_server import search_connection
from preflight.tokens import Tokenizer
from tests.conftest import free_port

_spec = importlib.util.spec_from_file_location("probe_recall", REPO / "spikes" / "probe_recall.py")
probe_recall = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe_recall)

pytestmark = pytest.mark.relate

CASES = yaml.safe_load((REPO / "tests" / "oracle" / "search.yaml").read_text("utf-8"))
PROVIDER = FixtureProvider(REPO / "fixtures" / "embeddings.json")
KEYS = tuple(sorted(t.key for t in TOOLS.values()))
ENGLISH, KOREAN = CASES["embedded"]["english"], CASES["embedded"]["korean"]
GUARD = "MATCH (st:SearchIndexState) WHERE st.provider_id = $p WITH st MATCH (d:SearchDoc) "


class Store:
    def __init__(self, root, pair):
        self.root, self.pair = root, pair
        self.driver = neo4j.GraphDatabase.driver(pair.bolt_uri, auth=(DB_USER, pair.password))

    def pipeline(self, reset=False, tokenizer=None):
        return prepare_graph(
            workdir=self.root,
            bolt_port=self.pair.bolt_port,
            password=self.pair.password,
            driver=self.driver,
            table=load_table(),
            provider=ProviderSpec("fixture"),
            reset=reset,
            tokenizer=tokenizer,
        ).publication

    @asynccontextmanager
    async def reader(self):
        auth = base64.b64encode(f"{DB_USER}:{self.pair.password}".encode()).decode()
        headers = {"Authorization": "Basic " + auth}
        async with streamablehttp_client(self.pair.mcp_url, headers=headers) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session

    def rows(self, statement, **params):
        records, _, _ = self.driver.execute_query(statement, params)
        return [dict(r) for r in records]


@pytest.fixture(scope="module")
def tokenizer():
    return Tokenizer()


@pytest.fixture(scope="module")
def published(tmp_path_factory, tokenizer):
    root = tmp_path_factory.mktemp("search")
    with relate_pair(
        root / "store",
        bolt_port=free_port(),
        mcp_port=free_port(),
        password=secrets.token_urlsafe(24),
    ) as pair:
        store = Store(root, pair)
        pub = store.pipeline(tokenizer=tokenizer)
        yield store, pub
        store.driver.close()


def test_publication_holds_one_doc_per_exposed_tool(published, tokenizer):
    store, pub = published
    assert pub.keys == KEYS and pub.provider_id == PROVIDER.provider_id
    docs = store.rows(
        "MATCH (d:SearchDoc) "
        "RETURN d.key AS key, d.tokens AS tokens, d.search_fp AS fp ORDER BY key"
    )
    by_key = {t.key: t.description for t in TOOLS.values()}
    assert docs == [
        {
            "key": k,
            "tokens": tokenizer.tokens(by_key[k]),
            "fp": search_fp(by_key[k], pub.provider_id),
        }
        for k in KEYS
    ]
    assert store.rows(
        "MATCH (st:SearchIndexState) RETURN st.generation AS g, st.provider_id AS p, "
        "st.publish_id AS id"
    ) == [{"g": 1, "p": pub.provider_id, "id": pub.publish_id}]


def test_barrier_passes_for_this_publication_and_times_out_for_another(published):
    store, pub = published

    async def body():
        async with store.reader() as r:
            await wait_visible(r, pub)
            for other in (
                replace(pub, publish_id="0" * 32),
                replace(pub, provider_id="fixture:" + "0" * 64),
                replace(pub, keys=pub.keys[:-1]),
                replace(pub, keys=(*pub.keys, "fixture::not_published")),
            ):
                with pytest.raises(SearchIndexError, match="did not show publication"):
                    await wait_visible(r, other, timeout=0.3)

    asyncio.run(body())


def test_a_second_publish_is_refused_and_leaves_the_first(published, tokenizer):
    store, pub = published
    with pytest.raises(
        SearchIndexError, match=r"already indexed \(5 SearchDoc, 1 SearchIndexState\)"
    ):
        index_tools(store.driver, tokenizer, PROVIDER)
    assert store.rows("MATCH (st:SearchIndexState) RETURN st.publish_id AS id") == [
        {"id": pub.publish_id}
    ]
    assert len(store.rows("MATCH (d:SearchDoc) RETURN d.key AS k")) == len(KEYS)


async def _full_text(r, provider_id, terms):
    statement = (
        GUARD + f"SEARCH d IN (FULLTEXT INDEX {TEXT_INDEX} FOR $t LIMIT 20) SCORE AS s "
        "RETURN d.key AS key, s ORDER BY s DESC, key LIMIT 20"
    )
    rows = await _read(r, statement, {"p": provider_id, "t": terms})
    assert not isinstance(rows, str), rows
    return [row["key"] for row in rows]


def test_full_text_search_cases(published, tokenizer):
    store, pub = published

    async def body():
        out = []
        async with store.reader() as r:
            await wait_visible(r, pub)
            for case in CASES["full_text"]:
                terms = case["query"] if case.get("raw") else tokenizer.tokens(case["query"])
                out.append(
                    (
                        case["query"],
                        bool(case.get("raw")),
                        await _full_text(r, pub.provider_id, terms),
                    )
                )
        return out

    got = asyncio.run(body())
    assert got == [(c["query"], bool(c.get("raw")), c["keys"]) for c in CASES["full_text"]]


def test_vector_and_combine_rankings(published, tokenizer):
    """Vector alone and search_tools' COMBINE on the recorded fixture, compared by value."""
    store, pub = published
    vector = (
        GUARD + f"SEARCH d IN (VECTOR INDEX {VECTOR_INDEX} FOR $q LIMIT $k) SCORE AS s "
        "RETURN d.key AS key, s ORDER BY s DESC, key LIMIT $k"
    )

    async def body():
        out = []
        async with store.reader() as r:
            await wait_visible(r, pub)
            for case in CASES["ranked"]:
                params = {
                    "p": pub.provider_id,
                    "q": PROVIDER.embed([case["query"]])[0],
                    "k": case["k"],
                }
                rows = await _read(r, vector, params)
                assert not isinstance(rows, str), rows
                found = await search(r, tokenizer, PROVIDER, case["query"], case["k"])
                out.append(
                    {
                        "query": case["query"],
                        "k": case["k"],
                        "vector": [row["key"] for row in rows],
                        "combine": [row["key"] for row in found["results"]],
                    }
                )
        return out

    assert asyncio.run(body()) == CASES["ranked"]


def test_recall_table_matches_the_committed_result(published, tokenizer):
    """spikes/probe_recall.py's table, measured here on the same pipeline, equals the file."""

    async def body():
        async with store.reader() as r:
            await wait_visible(r, pub)
            return await probe_recall.measure(r, tokenizer, PROVIDER, probe_recall.load_cases())

    store, pub = published
    rows = asyncio.run(body())
    got = probe_recall.render(rows, PROVIDER.provider_id).splitlines()
    want = (REPO / "spikes" / "results" / "recall.txt").read_text("utf-8").splitlines()
    assert got == want


def test_reset_then_republish_needs_the_new_publication(tmp_path, tokenizer):
    """toolgraph reset empties the graph; the barrier then refuses the old publish_id."""
    with relate_pair(
        tmp_path / "store",
        bolt_port=free_port(),
        mcp_port=free_port(),
        password=secrets.token_urlsafe(24),
    ) as pair:
        store = Store(tmp_path, pair)
        first = store.pipeline(tokenizer=tokenizer)
        second = store.pipeline(reset=True, tokenizer=tokenizer)
        assert second.publish_id != first.publish_id and second.keys == first.keys

        async def body():
            async with store.reader() as r:
                await wait_visible(r, second)
                with pytest.raises(SearchIndexError, match=first.publish_id):
                    await wait_visible(r, first, timeout=0.3)

        asyncio.run(body())
        store.driver.close()


def test_an_index_with_another_definition_stops_before_publishing(tmp_path):
    password = secrets.token_urlsafe(24)
    port = free_port()
    with relate_writer(tmp_path / "store", bolt_port=port, password=password):
        with neo4j.GraphDatabase.driver(f"bolt://127.0.0.1:{port}", auth=(DB_USER, password)) as d:
            d.execute_query(
                f"CREATE VECTOR INDEX {VECTOR_INDEX} FOR (d:SearchDoc) ON (d.emb) OPTIONS "
                "{indexConfig: {`vector.dimensions`: 8, `vector.similarity_function`: 'cosine'}}"
            )
            with (
                d.session() as s,
                pytest.raises(SearchIndexError, match="sd_vec is not the expected"),
            ):
                ensure_indexes(s)
            d.execute_query(f"DROP INDEX {VECTOR_INDEX}")
            d.execute_query(f"DROP INDEX {TEXT_INDEX}")  # the first call created it
            d.execute_query(f"CREATE FULLTEXT INDEX {TEXT_INDEX} FOR (d:SearchDoc) ON EACH [d.key]")
            with (
                d.session() as s,
                pytest.raises(SearchIndexError, match="sd_text is not the expected"),
            ):
                ensure_indexes(s)
            records, _, _ = d.execute_query("MATCH (n) RETURN count(n) AS n")
            assert records[0]["n"] == 0


class SameVector:
    """The fixture's id, and one vector for every text: only the tokens differ between queries."""

    def __init__(self, provider_id=PROVIDER.provider_id):
        self.provider_id = provider_id
        self.vector = PROVIDER.embed([ENGLISH])[0]

    def embed(self, texts):
        return [self.vector for _ in texts]


def test_search_lowercases_full_text_operators(published, tokenizer):
    """Measured: uppercase AND is an operator ('stale AND backup' matches nothing alone)."""
    store, pub = published

    async def body():
        async with store.reader() as r:
            await wait_visible(r, pub)
            plain = await search(r, tokenizer, SameVector(), "stale backup", k=5)
            upper = await search(r, tokenizer, SameVector(), "stale AND backup", k=5)
            raw = await _full_text(r, pub.provider_id, "stale AND backup")
        return plain, upper, raw

    plain, upper, raw = asyncio.run(body())
    assert raw == []  # the operator, when sent as typed
    assert upper["tokens"] == "stale AND backup"
    assert upper["results"] == plain["results"] and len(plain["results"]) == 5


def test_search_with_another_provider_finds_nothing_and_says_why(published, tokenizer):
    store, pub = published

    async def body():
        async with store.reader() as r:
            await wait_visible(r, pub)
            return await search(r, tokenizer, SameVector("fixture:" + "0" * 64), "stale files")

    got = asyncio.run(body())
    assert got["results"] == []
    assert got["diagnosis"] == (
        f"the index was published with provider ['{pub.provider_id}'], not fixture:{'0' * 64}"
    )


@asynccontextmanager
async def _search_server(store, spec):
    conn = search_connection(spec, reader_url=store.pair.mcp_url, password=store.pair.password)
    params = StdioServerParameters(
        command=conn["command"], args=conn["args"], env=conn["env"], cwd=conn["cwd"]
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        yield session


def _body(result):
    return json.loads("".join(c.text for c in result.content))


def test_search_tools_server_answers_like_search(published, tokenizer):
    store, pub = published

    async def body():
        async with store.reader() as r:
            await wait_visible(r, pub)
            direct = await search(r, tokenizer, PROVIDER, KOREAN, k=3)
        async with _search_server(store, ProviderSpec("fixture")) as s:
            listed = await s.list_tools()
            served = await s.call_tool("search_tools", {"query": KOREAN, "k": 3})
            refused = [
                await s.call_tool("search_tools", args)
                for args in (
                    {"query": ""},
                    {"query": "stale files", "k": 0},
                    {"query": "stale files", "k": 21},
                    {"query": "stale files", "k": True},
                    {"query": "stale files", "limit": 3},
                )
            ]
            unknown = await s.call_tool("search_tools", {"query": "a text nobody recorded"})
        return direct, listed, served, refused, unknown

    direct, listed, served, refused, unknown = asyncio.run(body())
    assert [t.name for t in listed.tools] == ["search_tools"]
    assert listed.tools[0].annotations.readOnlyHint is True
    assert not served.isError and _body(served) == direct
    assert [r["key"] for r in direct["results"]][0] == "fixture::disk_usage"
    assert direct["tokens"] == "백업 파일 지우 공간 확보" and len(direct["results"]) == 3
    assert [(r.isError, _body(r)["code"]) for r in refused] == [(True, "BAD_REQUEST")] * 5
    assert unknown.isError and _body(unknown)["code"] == "EMBEDDING_FAILED"


def test_search_tools_server_with_another_fixture_says_so(published, tmp_path):
    """The index and search_tools built from different fixture files: no row, and why."""
    store, pub = published
    other = tmp_path / "embeddings.json"
    other.write_bytes((REPO / "fixtures" / "embeddings.json").read_bytes() + b"\n")

    async def body():
        async with _search_server(store, ProviderSpec("fixture", other)) as s:
            return _body(await s.call_tool("search_tools", {"query": ENGLISH}))

    got = asyncio.run(body())
    assert got["results"] == [] and pub.provider_id in got["diagnosis"]
