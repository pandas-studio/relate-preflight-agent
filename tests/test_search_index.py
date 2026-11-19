"""The search index on a real Relate writer/reader pair: publish, the reader barrier, search cases.

The module store runs the demo pipeline (crawl of the real fixture server) and
publishes the index once, with the committed fixture provider. Reads go
through the reader's MCP ``read_cypher`` (``--read-only=live --safe``).
"""

from __future__ import annotations

import asyncio
import base64
import secrets
from contextlib import asynccontextmanager
from dataclasses import replace

import neo4j
import pytest
import yaml
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from fixtures.server import TOOLS
from preflight.embeddings import FixtureProvider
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
    search_fp,
    wait_visible,
)
from preflight.tokens import Tokenizer
from tests.conftest import free_port

pytestmark = pytest.mark.relate

CASES = yaml.safe_load((REPO / "tests" / "oracle" / "search.yaml").read_text("utf-8"))
PROVIDER = FixtureProvider(REPO / "fixtures" / "embeddings.json")
KEYS = tuple(sorted(t.key for t in TOOLS.values()))
GUARD = "MATCH (st:SearchIndexState) WHERE st.provider_id = $p WITH st MATCH (d:SearchDoc) "


class Store:
    def __init__(self, root, pair):
        self.root, self.pair = root, pair
        self.driver = neo4j.GraphDatabase.driver(pair.bolt_uri, auth=(DB_USER, pair.password))

    def pipeline(self, reset=False):
        return prepare_graph(
            workdir=self.root,
            bolt_port=self.pair.bolt_port,
            password=self.pair.password,
            driver=self.driver,
            table=load_table(),
            reset=reset,
        )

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
        store.pipeline()
        pub = index_tools(store.driver, tokenizer, PROVIDER)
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


def test_vector_and_combine_structure(published, tokenizer):
    store, pub = published
    sources = {
        "vector": f"VECTOR INDEX {VECTOR_INDEX} FOR $q LIMIT $k",
        "combine": f"COMBINE (VECTOR INDEX {VECTOR_INDEX} FOR $q LIMIT $k, "
        f"FULLTEXT INDEX {TEXT_INDEX} FOR $t LIMIT $k) USING WRRF LIMIT $k",
    }

    async def body():
        out = []
        async with store.reader() as r:
            await wait_visible(r, pub)
            for case in CASES["structure"]:
                params = {
                    "p": pub.provider_id,
                    "q": PROVIDER.embed([case["query"]])[0],
                    "t": tokenizer.tokens(case["query"]),
                    "k": case["k"],
                }
                for name, source in sources.items():
                    statement = (
                        GUARD + f"SEARCH d IN ({source}) SCORE AS s "
                        "RETURN d.key AS key, s ORDER BY s DESC, key LIMIT $k"
                    )
                    rows = await _read(r, statement, params)
                    assert not isinstance(rows, str), rows
                    out.append((case["query"], name, rows))
        return out

    for query, name, rows in asyncio.run(body()):
        keys, scores = [r["key"] for r in rows], [r["s"] for r in rows]
        case = next(c for c in CASES["structure"] if c["query"] == query)
        assert len(rows) == min(case["k"], len(KEYS)), (query, name)
        assert len(set(keys)) == len(keys) and set(keys) <= set(KEYS), (query, name)
        assert scores == sorted(scores, reverse=True), (query, name)


def test_reset_then_republish_needs_the_new_publication(tmp_path, tokenizer):
    """toolgraph reset empties the graph; the barrier then refuses the old publish_id."""
    with relate_pair(
        tmp_path / "store",
        bolt_port=free_port(),
        mcp_port=free_port(),
        password=secrets.token_urlsafe(24),
    ) as pair:
        store = Store(tmp_path, pair)
        store.pipeline()
        first = index_tools(store.driver, tokenizer, PROVIDER)
        store.pipeline(reset=True)
        second = index_tools(store.driver, tokenizer, PROVIDER)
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
