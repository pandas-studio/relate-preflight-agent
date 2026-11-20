"""The tool search index: published once per empty graph, then awaited on the reader (plan v9).

    exposed_tools -> build_docs -> ensure_indexes -> publish     (writer, Bolt)
    wait_visible                                                  (reader, MCP read_cypher)
    search                                                        (reader, MCP read_cypher)

One ``(:SearchDoc {key, tokens, emb, search_fp})`` per Tool that some server
EXPOSES at indexing time, and one ``(:SearchIndexState {generation: 1,
provider_id, publish_id})``, all created in a single write transaction that
first checks the graph holds neither. Relate's full-text source refuses a
``WHERE`` (spike g), so documents carry no generation and a graph is published
once: a second publish into the same graph is refused; ``toolgraph reset``
deletes every node, after which the graph can be published again.

Everything that can fail runs before the transaction: reading the tools, the
kiwi tokens and the embeddings, and the index definitions. The indexes have
fixed names; ``IF NOT EXISTS`` accepts an index of that name with another
definition, so each definition is read back and compared.

The reader follows the writer's commits with a delay. ``wait_visible`` polls
the vector source alone and the full-text source alone (``'*'`` matches every
document with tokens), each with a LIMIT one above the number of published
keys, until in both every row carries this publication's ``publish_id`` and
the keys are exactly the published ones. Because the publish is one
transaction into a graph checked empty inside it, that is the whole commit.
The barrier does not look for nodes some other client writes afterwards: a run
owns its store, and writing to it from elsewhere is not supported (as for the
gate).

``search`` is what ``search_tools`` runs: one fixed statement, every value a
parameter. The query's embedding goes to the vector source and its kiwi tokens,
lowercased, to the full-text source; Relate fuses the two ranks (WRRF, weight 1,
constant 60) and the outer ``ORDER BY s DESC, key`` breaks ties by key. With a
``translation`` (the same request in the other language) the statement has four
sources instead, the query's and the translation's embedding and tokens, fused
the same way: a description in one language is then reachable from a request
in the other by both meaning and words. The
state row in the driving ``MATCH`` must carry the searching provider's id, so a
graph with no publication, or one published with another provider, returns no
row; ``search`` then reads the state once to say which. Measured on Relate
1.1.0: the full-text query language takes uppercase ``AND``/``OR``/``NOT`` as
operators and lowercase ones as terms (the analyzer lowercases the index, so
``Stale`` and ``stale`` match alike); kiwi drops ``*``, quotes, parentheses and
``-``. Tokens that come out empty (``"?"``) leave the full-text source
contributing nothing, and the vector source ranks alone.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
import time
from dataclasses import dataclass

from preflight.embeddings import DIMENSIONS
from preflight.tokens import KIWI_VERSION, MODEL_VERSION, TOKEN_POLICY

VECTOR_INDEX = "sd_vec"
TEXT_INDEX = "sd_text"
_CREATE_VECTOR = (
    f"CREATE VECTOR INDEX {VECTOR_INDEX} IF NOT EXISTS FOR (d:SearchDoc) ON (d.emb) "
    f"OPTIONS {{indexConfig: {{`vector.dimensions`: {DIMENSIONS}, "
    "`vector.similarity_function`: 'cosine'}}"
)
_CREATE_TEXT = (
    f"CREATE FULLTEXT INDEX {TEXT_INDEX} IF NOT EXISTS FOR (d:SearchDoc) ON EACH [d.tokens]"
)
_SHOW_INDEXES = (
    "SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, properties, options "
    "WHERE name IN $names "
    "RETURN name, type, entityType, labelsOrTypes, properties, options ORDER BY name"
)
# What Relate 1.1.0 reports for the two statements above (measured), reduced to
# what decides a search: kind, node label, property, and the analyzer or the vector shape.
_EXPECTED_INDEXES = {
    TEXT_INDEX: (
        "FULLTEXT",
        ["SearchDoc"],
        ["tokens"],
        {"fulltext.analyzer": "standard-no-stop-words"},
    ),
    VECTOR_INDEX: (
        "VECTOR",
        ["SearchDoc"],
        ["emb"],
        {"vector.dimensions": DIMENSIONS, "vector.similarity_function": "COSINE"},
    ),
}

_EXPOSED = (
    "MATCH (:MCPServer)-[:EXPOSES]->(t:Tool) "
    "RETURN DISTINCT t.key AS key, t.description AS description ORDER BY key"
)
_COUNTS = (
    "OPTIONAL MATCH (d:SearchDoc) WITH count(d) AS docs "
    "OPTIONAL MATCH (st:SearchIndexState) RETURN docs, count(st) AS states"
)
_CREATE_DOCS = (
    "UNWIND $docs AS doc CREATE (:SearchDoc {key: doc.key, tokens: doc.tokens, "
    f"emb: vector(doc.emb, {DIMENSIONS}, FLOAT32), search_fp: doc.search_fp}})"
)
_CREATE_STATE = (
    "CREATE (:SearchIndexState {generation: 1, provider_id: $provider, publish_id: $publish})"
)

_GUARD = "MATCH (st:SearchIndexState) WHERE st.provider_id = $p WITH st MATCH (d:SearchDoc) "
_VISIBLE = {
    "vector": f"SEARCH d IN (VECTOR INDEX {VECTOR_INDEX} FOR $q LIMIT $n)",
    "full-text": f"SEARCH d IN (FULLTEXT INDEX {TEXT_INDEX} FOR '*' LIMIT $n)",
}
_PROBE_VECTOR = [1.0] + [0.0] * (DIMENSIONS - 1)

MAX_K = 20
_RANKED = " SCORE AS s RETURN d.key AS key, s ORDER BY s DESC, key LIMIT $k"
SEARCH = (
    _GUARD + f"SEARCH d IN (COMBINE (VECTOR INDEX {VECTOR_INDEX} FOR $q LIMIT $k, "
    f"FULLTEXT INDEX {TEXT_INDEX} FOR $t LIMIT $k) USING WRRF LIMIT $k)" + _RANKED
)
SEARCH_TRANSLATED = (
    _GUARD + f"SEARCH d IN (COMBINE (VECTOR INDEX {VECTOR_INDEX} FOR $q LIMIT $k, "
    f"VECTOR INDEX {VECTOR_INDEX} FOR $q2 LIMIT $k, "
    f"FULLTEXT INDEX {TEXT_INDEX} FOR $t LIMIT $k, "
    f"FULLTEXT INDEX {TEXT_INDEX} FOR $t2 LIMIT $k) USING WRRF LIMIT $k)" + _RANKED
)
_STATES = "MATCH (st:SearchIndexState) RETURN st.provider_id AS p ORDER BY p LIMIT 2"


class SearchIndexError(RuntimeError):
    pass


class SearchRequestError(SearchIndexError):
    """A search request that is refused before anything is read."""


class _Omitted:
    def __repr__(self) -> str:
        return "OMITTED"


# No translation was given. Distinct from None: a translation sent as null is refused.
OMITTED = _Omitted()


@dataclass(frozen=True)
class Publication:
    publish_id: str
    provider_id: str
    keys: tuple[str, ...]  # ascending


def search_fp(description: str, provider_id: str, policy: str = TOKEN_POLICY) -> str:
    """What a document's tokens and vector were made from."""
    parts = [description, provider_id, KIWI_VERSION, MODEL_VERSION, policy]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()


def exposed_tools(session) -> list[tuple[str, str]]:
    return [(r["key"], r["description"]) for r in session.run(_EXPOSED)]


def build_docs(tools: list[tuple[str, str]], tokenizer, provider) -> list[dict]:
    """One document per tool, in key order; refuses anything that would publish a hole."""
    if not tools:
        raise SearchIndexError("no exposed tools to index")
    for key, description in tools:
        if not isinstance(key, str) or not key:
            raise SearchIndexError(f"a tool has no key: {key!r}")
        if not isinstance(description, str) or not description.strip():
            raise SearchIndexError(f"tool {key} has no description")
    keys = [key for key, _ in tools]
    if len(set(keys)) != len(keys):
        raise SearchIndexError(
            f"tool keys repeat: {sorted(k for k in set(keys) if keys.count(k) > 1)}"
        )
    tools = sorted(tools)
    tokens = [tokenizer.tokens(description) for _, description in tools]
    for (key, _), tok in zip(tools, tokens, strict=True):
        if not tok:
            raise SearchIndexError(f"tool {key}: its description has no searchable tokens")
    vectors = provider.embed([description for _, description in tools])
    if len(vectors) != len(tools):
        raise SearchIndexError(f"{len(vectors)} embeddings for {len(tools)} tools")
    return [
        {
            "key": key,
            "tokens": tok,
            "emb": vector,
            "search_fp": search_fp(description, provider.provider_id, tokenizer.policy),
        }
        for (key, description), tok, vector in zip(tools, tokens, vectors, strict=True)
    ]


def ensure_indexes(session) -> None:
    session.run(_CREATE_VECTOR).consume()
    session.run(_CREATE_TEXT).consume()
    rows = list(session.run(_SHOW_INDEXES, names=sorted(_EXPECTED_INDEXES)))
    found = {r["name"]: r for r in rows}
    for name, (kind, labels, props, config) in _EXPECTED_INDEXES.items():
        r = found.get(name)
        got_config = ((r["options"] or {}).get("indexConfig") or {}) if r else {}
        if (
            r is None
            or r["entityType"] != "NODE"
            or (r["type"], r["labelsOrTypes"], r["properties"]) != (kind, labels, props)
            or any(got_config.get(k) != v for k, v in config.items())
        ):
            shown = dict(r) if r else None
            raise SearchIndexError(f"index {name} is not the expected definition: {shown}")


def publish(driver, docs: list[dict], provider_id: str) -> Publication:
    """The single publish: documents and state in one write tx, into a graph that has neither."""
    publish_id = secrets.token_hex(16)

    def tx(t):
        counts = t.run(_COUNTS).single()
        if (counts["docs"], counts["states"]) != (0, 0):
            raise SearchIndexError(
                f"the graph is already indexed ({counts['docs']} SearchDoc, "
                f"{counts['states']} SearchIndexState); reset it before indexing again"
            )
        t.run(_CREATE_DOCS, docs=docs).consume()
        t.run(_CREATE_STATE, provider=provider_id, publish=publish_id).consume()

    with driver.session() as session:
        session.execute_write(tx)
    return Publication(publish_id, provider_id, tuple(d["key"] for d in docs))


def index_tools(driver, tokenizer, provider) -> Publication:
    with driver.session() as session:
        docs = build_docs(exposed_tools(session), tokenizer, provider)
        ensure_indexes(session)
    return publish(driver, docs, provider.provider_id)


async def _read(reader, statement: str, params: dict):
    """Rows as dicts, or an error string (the reader may not have the commit yet)."""
    res = await reader.call_tool("read_cypher", {"statement": statement, "parameters": params})
    text = "".join(getattr(c, "text", "") for c in res.content)
    if res.isError:
        return f"error: {text[:200]}"
    try:
        body = json.loads(text)
    except ValueError:
        return f"unreadable result: {text[:200]}"
    if body.get("error"):
        return f"error: {str(body['error'])[:200]}"
    return body["rows"]


async def visible(reader, pub: Publication) -> dict[str, object]:
    """Per source: True when it shows exactly this publication, else what it showed.

    The LIMIT is one more than the published keys, so a document beyond them shows up.
    """
    n = len(pub.keys) + 1
    params = {"p": pub.provider_id, "q": _PROBE_VECTOR, "n": n}
    out: dict[str, object] = {}
    for name, search in _VISIBLE.items():
        statement = (
            _GUARD + search + " SCORE AS s RETURN st.publish_id AS pid, d.key AS key LIMIT $n"
        )
        rows = await _read(reader, statement, params)
        if isinstance(rows, str):
            out[name] = rows
            continue
        pids = sorted({r["pid"] for r in rows})
        keys = sorted(r["key"] for r in rows)
        out[name] = True if (pids, keys) == ([pub.publish_id], list(pub.keys)) else (pids, keys)
    return out


async def wait_visible(reader, pub: Publication, timeout: float = 10.0, interval: float = 0.05):
    """Return once both sources show exactly ``pub``; raise SearchIndexError at ``timeout``.

    Each attempt gets only the time left, so a slow or stalled reader cannot hold
    the caller past the deadline.
    """
    deadline = time.monotonic() + timeout
    seen: object = "no read finished"
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            seen = await asyncio.wait_for(visible(reader, pub), remaining)
        except TimeoutError:
            break
        if all(v is True for v in seen.values()):
            return
        await asyncio.sleep(min(interval, max(0.0, deadline - time.monotonic())))
    raise SearchIndexError(
        f"the reader did not show publication {pub.publish_id} within {timeout} s: {seen}"
    )


def check_request(query, k, translation=OMITTED) -> None:
    if not isinstance(query, str) or not query.strip():
        raise SearchRequestError("query must be a non-empty string")
    if translation is not OMITTED and (not isinstance(translation, str) or not translation.strip()):
        raise SearchRequestError("translation must be a non-empty string when given")
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= MAX_K:
        raise SearchRequestError(f"k must be an integer from 1 to {MAX_K}")


async def search(reader, tokenizer, provider, query: str, k: int = 5, translation=OMITTED) -> dict:
    """The ranked candidates for ``query``: ``{query, tokens, results: [{key, score}]}``.

    With a ``translation`` the body also has ``translation`` and
    ``translation_tokens``, and the four-source statement runs; both texts are
    embedded in one call. With no result, ``diagnosis`` says whether the graph
    has no publication or one from another provider. Any failed read, the
    diagnostic one included and whether the reader answers with an error or the
    call raises, raises ``SearchIndexError``.
    """
    check_request(query, k, translation)
    translated = translation is not OMITTED
    tokens = tokenizer.tokens(query)
    texts = [query, translation] if translated else [query]
    vectors = provider.embed(texts)  # each provider checks one vector per text
    params = {"p": provider.provider_id, "q": vectors[0], "t": tokens.lower(), "k": k}
    body: dict = {"query": query, "tokens": tokens}
    if translated:
        translation_tokens = tokenizer.tokens(translation)
        params.update(q2=vectors[1], t2=translation_tokens.lower())
        body.update(translation=translation, translation_tokens=translation_tokens)
    rows = await _search_read(reader, SEARCH_TRANSLATED if translated else SEARCH, params)
    body["results"] = [{"key": r["key"], "score": r["s"]} for r in rows]
    if not rows:
        body["diagnosis"] = await _diagnose(reader, provider.provider_id)
    return body


async def _search_read(reader, statement: str, params: dict) -> list:
    try:
        rows = await _read(reader, statement, params)
    except Exception as exc:  # an MCP error or a closed session: the search failed
        raise SearchIndexError(f"search failed: {type(exc).__name__}: {exc}"[:300]) from exc
    if isinstance(rows, str):
        raise SearchIndexError(f"search failed: {rows}")
    return rows


async def _diagnose(reader, provider_id: str) -> str:
    found = [r["p"] for r in await _search_read(reader, _STATES, {})]
    if not found:
        return "the graph has no published search index"
    if found != [provider_id]:
        return f"the index was published with provider {found}, not {provider_id}"
    return "the published index matched nothing"
