"""Probe (spike g): SearchDoc indexes and hybrid SEARCH on the Relate server pair.

Answers the questions plan B left open before the search design is fixed:

A. generation filter in the statement (the plan's design). Store A holds a
   published generation 2 next to 30 retired generation-1 documents that are
   nearer to every query, and asks
   - (0) which index DDL Relate accepts: a 1536-d cosine vector index that
     declares ``gen`` in ``WITH [...]``, and the same on a full-text index;
     how a FLOAT32 vector is stored;
   - (1) whether a SEARCH source ``WHERE`` takes a ``WITH``-bound variable,
     on the vector source and on the full-text source;
   - (3) whether retired documents starve a source ``LIMIT``;
   - whether the generation can instead ride in the full-text query string.
B. publication by label. Store B indexes only ``:SearchDoc``; a new generation
   is written as ``:SearchDocStaged`` and published by one write transaction
   that deletes the old documents and relabels the staged ones. It asks
   - (2) whether the reader ever sees a mix of the two generations;
   - the ``COMBINE ... USING WRRF`` details: bound WEIGHT and WITH CONSTANT,
     ties, one or both sources empty, a wrong-dimension query, a provider
     mismatch in the driving row;
   - what survives toolgraph's reset (``MATCH (n) ... DETACH DELETE n``);
   - pre-tokenized Korean through the server; embedding procedures by name.
C. publication by direct replacement. One write transaction deletes every
   ``:SearchDoc``, creates the new generation's documents (``UNWIND``, key
   order) and stamps the state with a fresh ``publish_id``; no staged label.
   Generations alternate between two disjoint key sets of equal size, so a
   stale, partial or mixed index view cannot pass as the expected one. Each
   reader poll runs the vector source alone, the full-text source alone and
   the ``COMBINE`` with every LIMIT at the corpus size (the full-text source
   alone queries ``'*'``, which matches every document), and must return the
   expected ``publish_id`` together with exactly that generation's key set.
   20 publishes of 6 documents, then 6 -> 200.
D. the single publish plan v9 adopts: one publish into a store with no
   ``SearchDoc`` and no state (the transaction checks both). A publish that
   raises after creating 200 documents, or after also creating the state,
   must leave writer and reader empty, read without the state guard;
   the real publish must become visible whole on every source; a second
   publish into the same store must be refused and leave the first in place.

Every read goes through the reader's MCP ``read_cypher`` (``--read-only=live
--safe``), as ``search_tools`` will. Both servers run with
``RELATE_PREVIEW=hybrid-search``; until plan B adds it to
``preflight/relate_server.py`` the probe adds it here. Expected values are
written from the document layout below; fused scores are computed from the
documented formula ``sum(weight / (constant + rank + 1))``.

Run: .venv/bin/python -I spikes/probe_search.py <scratch-dir>
Prints credential-free, path-free lines only.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import secrets
import socket
import sys
import time
from pathlib import Path

import neo4j
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

import preflight.relate_server as relate_server

D = 1536
FAILURES: list[str] = []
_serve_env = relate_server.serve_env


def _preview_env(user, password, base_env=None):
    env = _serve_env(user, password, base_env)
    env["RELATE_PREVIEW"] = "hybrid-search"
    return env


relate_server.serve_env = _preview_env


def vec(*pairs: tuple[int, float]) -> list[float]:
    v = [0.0] * D
    for i, weight in pairs:
        v[i] = float(weight)
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


E0 = vec((0, 1))


def fused(*sources: tuple[int, float], constant: float = 60) -> float:
    """WRRF from (0-based rank, weight) pairs, one per source the entity is in."""
    return round(sum(w / (constant + rank + 1) for rank, w in sources), 5)


def expect(label: str, actual, expected) -> None:
    ok = actual == expected
    print(f"[{'ok' if ok else 'FAIL'}] {label}: {json.dumps(actual, ensure_ascii=False)}")
    if not ok:
        print(f"       expected: {json.dumps(expected, ensure_ascii=False)}")
        FAILURES.append(label)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def write(driver, statement: str, **params):
    """Rows, or ``("error", <message head>)``."""
    try:
        records, _, _ = driver.execute_query(statement, params)
    except neo4j.exceptions.Neo4jError as exc:
        return ("error", (exc.message or str(exc)).split("\n")[0][:160])
    return [dict(r) for r in records]


class Reader:
    def __init__(self, session: ClientSession) -> None:
        self.session = session

    async def rows(self, statement: str, **params):
        """Row value lists (floats rounded to 5 places), or ``("error", <head>)``."""
        res = await self.session.call_tool(
            "read_cypher", {"statement": statement, "parameters": params}
        )
        text = "".join(getattr(c, "text", "") for c in res.content)
        if res.isError:
            return ("error", text.split("\n")[0][:160])
        body = json.loads(text)
        # Rows are column-keyed objects whose key order is not the column order.
        return [
            [round(row[c], 5) if isinstance(row[c], float) else row[c] for c in body["columns"]]
            for row in body["rows"]
        ]

    async def keys(self, statement: str, **params):
        rows = await self.rows(statement, **params)
        return rows if isinstance(rows, tuple) else [row[0] for row in rows]

    async def until(self, statement: str, expected, tries: int = 50, **params):
        """The reader follows the writer's commits with a lag; wait for a known state."""
        for _ in range(tries):
            got = await self.rows(statement, **params)
            if got == expected:
                return got
            await asyncio.sleep(0.05)
        return got


def error_has(result, needle: str):
    if isinstance(result, tuple) and needle in result[1]:
        return f"error: {needle}"
    return result


async def with_reader(pair, body) -> None:
    auth = base64.b64encode(f"neo4j:{pair.password}".encode()).decode()
    headers = {"Authorization": "Basic " + auth}
    async with streamablehttp_client(pair.mcp_url, headers=headers) as (read, write_, _):
        async with ClientSession(read, write_) as session:
            await session.initialize()
            await body(Reader(session))


VEC_DDL = (
    "CREATE VECTOR INDEX sd_vec IF NOT EXISTS FOR (d:SearchDoc) ON (d.emb){gen} "
    "OPTIONS {{indexConfig: {{`vector.dimensions`: {dims}, "
    "`vector.similarity_function`: 'cosine'}}}}"
)
STATE = "MATCH (st:SearchIndexState) WHERE st.provider_id = $p "
COUNT_DOCS = "MATCH (d:SearchDoc) RETURN count(d) AS n LIMIT 1"


# ---------------------------------------------------------------- store A
async def store_a(pair, driver) -> None:
    print("-- A. generation filter in the statement")
    expect(
        "A0. vector index WITH [d.gen]",
        write(driver, VEC_DDL.format(gen=" WITH [d.gen]", dims=D)),
        [],
    )
    ft_with = write(
        driver,
        "CREATE FULLTEXT INDEX sd_text_gen FOR (d:SearchDoc) ON EACH [d.tokens] WITH [d.gen]",
    )
    expect(
        "A0. full-text index WITH [d.gen] is a syntax error",
        error_has(ft_with, "WITH"),
        "error: WITH",
    )
    expect(
        "A0. full-text index on tokens and gtag",
        write(driver, "CREATE FULLTEXT INDEX sd_text FOR (d:SearchDoc) ON EACH [d.tokens, d.gtag]"),
        [],
    )
    expect(
        "A0. index definitions",
        write(
            driver,
            "SHOW INDEXES YIELD name, type, properties WHERE name STARTS WITH 'sd_' "
            "RETURN name, type, properties ORDER BY name",
        ),
        [
            {"name": "sd_text", "type": "FULLTEXT", "properties": ["tokens", "gtag"]},
            {"name": "sd_vec", "type": "VECTOR", "properties": ["emb", "gen"]},
        ],
    )
    write(driver, "CREATE (:SearchIndexState {generation: 2, provider_id: 'fixture:A'})")
    write(
        driver,
        "UNWIND range(0, 29) AS i CREATE (:SearchDoc {key: 'o' + toString(i), gen: 1, "
        "gtag: 'g1', tokens: 'stale file', emb: vector($e, 1536, FLOAT32)})",
        e=E0,
    )
    for key, tokens, emb in [
        ("c1", "stale", vec((0, 1), (1, 0.5))),
        ("c2", "stale file purge", vec((0, 1), (1, 1))),
        ("c3", "backup", vec((1, 1))),
    ]:
        write(
            driver,
            "CREATE (:SearchDoc {key: $k, gen: 2, gtag: 'g2', tokens: $t, "
            "emb: vector($e, 1536, FLOAT32)})",
            k=key,
            t=tokens,
            e=emb,
        )
    expect(
        "A0. stored type of vector($e, 1536, FLOAT32)",
        write(driver, "MATCH (d:SearchDoc {key: 'c1'}) RETURN valueType(d.emb) AS t"),
        [{"t": "VECTOR<FLOAT32 NOT NULL>(1536) NOT NULL"}],
    )
    short = write(driver, "RETURN vector($e, 1536, FLOAT32) AS v", e=[1.0] * 8)
    expect(
        "A0. vector() with 8 values for 1536",
        error_has(short, "dimension does not match"),
        "error: dimension does not match",
    )

    async def reads(r: Reader) -> None:
        await r.until(COUNT_DOCS, [[33]])
        head = STATE + "WITH st.generation AS g MATCH (d:SearchDoc) "
        vsrc = (
            "SEARCH d IN (VECTOR INDEX sd_vec FOR $q {where}LIMIT 3) SCORE AS s "
            "RETURN d.key LIMIT 3"
        )
        expect(
            "A3. vector, no filter, LIMIT 3: retired documents fill it",
            await r.keys(head + vsrc.format(where=""), p="fixture:A", q=E0),
            ["o0", "o1", "o2"],
        )
        expect(
            "A1/A3. vector WHERE d.gen = g (WITH-bound), LIMIT 3",
            await r.keys(head + vsrc.format(where="WHERE d.gen = g "), p="fixture:A", q=E0),
            ["c1", "c2", "c3"],
        )
        expect(
            "A1. same with a provider no state row has",
            await r.keys(head + vsrc.format(where="WHERE d.gen = g "), p="fixture:B", q=E0),
            [],
        )
        fsrc = (
            "SEARCH d IN (FULLTEXT INDEX sd_text FOR {q} {where}LIMIT 3) SCORE AS s "
            "RETURN d.key LIMIT 3"
        )
        expect(
            "A1. full-text WHERE d.gen = g",
            error_has(
                await r.keys(
                    head + fsrc.format(q="$t", where="WHERE d.gen = g "), p="fixture:A", t="stale"
                ),
                "WHERE cannot be used together with 'FULLTEXT INDEX'",
            ),
            "error: WHERE cannot be used together with 'FULLTEXT INDEX'",
        )
        expect(
            "A3. full-text, no filter, LIMIT 3",
            await r.keys(head + fsrc.format(q="$t", where=""), p="fixture:A", t="stale"),
            ["c1", "o0", "o1"],
        )
        expect(
            "A3. filtering after the source LIMIT loses c2",
            await r.keys(
                head + "SEARCH d IN (FULLTEXT INDEX sd_text FOR $t LIMIT 3) SCORE AS s "
                "WITH d, g WHERE d.gen = g RETURN d.key LIMIT 3",
                p="fixture:A",
                t="stale",
            ),
            ["c1"],
        )
        tagged = "'gtag:g' + toString(g) + ' AND ' + $t"
        expect(
            "A-tag. 'gtag:g2 AND stale'",
            await r.keys(head + fsrc.format(q=tagged, where=""), p="fixture:A", t="stale"),
            ["c1", "c2"],
        )
        # Parentheses are separators in Relate's query parser (no grouping):
        # 'gtag:g2 AND (stale OR backup)' is +gtag:g2 +stale backup, so c3 is lost.
        expect(
            "A-tag. 'gtag:g2 AND (stale OR backup)' drops c3",
            await r.keys(
                head + fsrc.format(q="'gtag:g' + toString(g) + ' AND (' + $t + ')'", where=""),
                p="fixture:A",
                t="stale OR backup",
            ),
            ["c1", "c2"],
        )
        expect(
            "A-tag. '+gtag:g2 +stale' ('+' is not an operator)",
            await r.keys(
                head + fsrc.format(q="'+gtag:g' + toString(g) + ' +' + $t", where=""),
                p="fixture:A",
                t="stale",
            ),
            ["c1", "o0", "o1"],
        )

    await with_reader(pair, reads)


# ---------------------------------------------------------------- store B
STAGED = [  # created in this order, so entity ids ascend in this order
    ("c1", "stale", vec((0, 1), (1, 0.5))),
    ("c2", "stale file purge", vec((0, 1), (1, 1))),
    ("c3", "backup", vec((1, 1))),
    ("tb", "tie", vec((5, 1))),
    ("ta", "tie", vec((5, 1))),
    ("kr", "오래된 파일 삭제", vec((7, 1))),
    # yb before ya: creation order opposite to key order, for the fused-tie check.
    ("yb", "tiezz", vec((20, 1), (21, 0.5))),
    ("ya", "tiezz extra words here", vec((20, 1))),
]


def publish(driver) -> int:
    def tx(t):
        t.run("MATCH (o:SearchDoc) DETACH DELETE o").consume()
        t.run("MATCH (n:SearchDocStaged) SET n:SearchDoc REMOVE n:SearchDocStaged").consume()
        return t.run(
            "MATCH (st:SearchIndexState) SET st.generation = 2, st.provider_id = 'fixture:A' "
            "RETURN st.generation AS g"
        ).single()["g"]

    with driver.session() as session:
        return session.execute_write(tx)


async def store_b(pair, driver) -> None:
    print("-- B. publication by label")
    write(driver, VEC_DDL.format(gen="", dims=D))
    write(
        driver, "CREATE FULLTEXT INDEX sd_text IF NOT EXISTS FOR (d:SearchDoc) ON EACH [d.tokens]"
    )
    write(driver, "CREATE (:SearchIndexState {generation: 1, provider_id: 'fixture:A'})")
    write(
        driver,
        "UNWIND range(0, 29) AS i CREATE (:SearchDoc {key: 'o' + toString(i), "
        "tokens: 'stale file', emb: vector($e, 1536, FLOAT32)})",
        e=E0,
    )
    for key, tokens, emb in STAGED:
        write(
            driver,
            "CREATE (:SearchDocStaged {key: $k, tokens: $t, emb: vector($e, 1536, FLOAT32)})",
            k=key,
            t=tokens,
            e=emb,
        )
    head = STATE + "WITH st MATCH (d:SearchDoc) "
    combine3 = head + (
        "SEARCH d IN (COMBINE (VECTOR INDEX sd_vec FOR $q LIMIT 3, "
        "FULLTEXT INDEX sd_text FOR $t LIMIT 3) USING WRRF LIMIT 3) SCORE AS s "
        "RETURN st.generation AS g, d.key AS k LIMIT 3"
    )
    old = [[1, "o0"], [1, "o1"], [1, "o2"]]
    new = [[2, "c1"], [2, "c2"], [2, "c3"]]

    async def reads(r: Reader) -> None:
        staged_count = "MATCH (d:SearchDocStaged) RETURN count(d) AS n LIMIT 1"
        await r.until(staged_count, [[len(STAGED)]])
        expect(
            "B2. before publish: generation 1 only",
            await r.rows(combine3, p="fixture:A", q=E0, t="stale"),
            old,
        )
        expect(
            "B2. a staged document is not in the index",
            await r.keys(
                "MATCH (d:SearchDocStaged) SEARCH d IN (VECTOR INDEX sd_vec FOR $q "
                "LIMIT 3) SCORE AS s RETURN d.key LIMIT 3",
                q=E0,
            ),
            [],
        )
        expect("B2. publish transaction", publish(driver), 2)
        polls, mixed = 0, []
        for _ in range(60):
            got = await r.rows(combine3, p="fixture:A", q=E0, t="stale")
            polls += 1
            if got not in (old, new):
                mixed.append(got)
            if got == new:
                break
            await asyncio.sleep(0.01)
        expect("B2. every poll is wholly one generation", mixed, [])
        expect("B2. after publish", got, new)
        print(f"     (reader showed generation 2 after {polls} poll(s))")
        expect(
            "B2. writer after publish: SearchDoc / SearchDocStaged",
            write(
                driver,
                "MATCH (d:SearchDoc) WITH count(d) AS a OPTIONAL MATCH (s:SearchDocStaged) "
                "RETURN a, count(s) AS b",
            ),
            [{"a": len(STAGED), "b": 0}],
        )

        base = (
            head + "SEARCH d IN (COMBINE (VECTOR INDEX sd_vec FOR $q LIMIT 10{wv}, "
            "FULLTEXT INDEX sd_text FOR $t LIMIT 10{wf}) USING WRRF{c} LIMIT 5) SCORE AS s "
            "RETURN d.key, s LIMIT 5"
        )
        plain = base.format(wv="", wf="", c="")
        # vector ranks for E0: c1, c2, then the orthogonal ones by id: c3, tb, ta, kr.
        # full-text ranks for 'stale': c1, c2.
        expect(
            "B-wrrf. defaults (weight 1, constant 60)",
            await r.rows(plain, p="fixture:A", q=E0, t="stale"),
            [
                ["c1", fused((0, 1), (0, 1))],
                ["c2", fused((1, 1), (1, 1))],
                ["c3", fused((2, 1))],
                ["tb", fused((3, 1))],
                ["ta", fused((4, 1))],
            ],
        )
        expect(
            "B-wrrf. WITH CONSTANT $c = 10",
            await r.rows(
                base.format(wv="", wf="", c=" WITH CONSTANT $c"),
                p="fixture:A",
                q=E0,
                t="stale",
                c=10,
            ),
            [
                ["c1", fused((0, 1), (0, 1), constant=10)],
                ["c2", fused((1, 1), (1, 1), constant=10)],
                ["c3", fused((2, 1), constant=10)],
                ["tb", fused((3, 1), constant=10)],
                ["ta", fused((4, 1), constant=10)],
            ],
        )
        expect(
            "B-wrrf. WEIGHT $wv = 2, $wf = 0.5",
            await r.rows(
                base.format(wv=" WEIGHT $wv", wf=" WEIGHT $wf", c=""),
                p="fixture:A",
                q=E0,
                t="stale",
                wv=2,
                wf=0.5,
            ),
            [
                ["c1", fused((0, 2), (0, 0.5))],
                ["c2", fused((1, 2), (1, 0.5))],
                ["c3", fused((2, 2))],
                ["tb", fused((3, 2))],
                ["ta", fused((4, 2))],
            ],
        )
        expect(
            "B-wrrf. 'USING WRRF CONSTANT 10' (no WITH)",
            error_has(
                await r.rows(
                    base.format(wv="", wf="", c=" CONSTANT 10"), p="fixture:A", q=E0, t="stale"
                ),
                "expected RightParen",
            ),
            "error: expected RightParen",
        )
        # tb was created before ta: equal scores order by entity id, not by key.
        expect(
            "B-wrrf. ties (tb, ta identical in both sources)",
            await r.rows(plain, p="fixture:A", q=vec((5, 1)), t="tie"),
            [
                ["tb", fused((0, 1), (0, 1))],
                ["ta", fused((1, 1), (1, 1))],
                ["c1", fused((2, 1))],
                ["c2", fused((3, 1))],
                ["c3", fused((4, 1))],
            ],
        )
        expect(
            "B-wrrf. full-text source empty",
            await r.rows(plain, p="fixture:A", q=E0, t="nomatch"),
            [
                ["c1", fused((0, 1))],
                ["c2", fused((1, 1))],
                ["c3", fused((2, 1))],
                ["tb", fused((3, 1))],
                ["ta", fused((4, 1))],
            ],
        )
        expect(
            "B-wrrf. vector source empty ($q = null)",
            await r.rows(plain, p="fixture:A", q=None, t="stale"),
            [["c1", fused((0, 1))], ["c2", fused((1, 1))]],
        )
        expect(
            "B-wrrf. both sources empty",
            await r.rows(plain, p="fixture:A", q=None, t="nomatch"),
            [],
        )
        expect(
            "B-wrrf. provider with no state row",
            await r.rows(plain, p="fixture:B", q=E0, t="stale"),
            [],
        )
        expect(
            "B-wrrf. 8-d query against the 1536-d index",
            error_has(
                await r.rows(plain, p="fixture:A", q=[1.0] * 8, t="stale"),
                "VectorIndexDimensionalityMismatch",
            ),
            "error: VectorIndexDimensionalityMismatch",
        )
        ft = (
            "MATCH (d:SearchDoc) SEARCH d IN (FULLTEXT INDEX sd_text FOR $t LIMIT 3) SCORE AS s "
            "RETURN d.key LIMIT 3"
        )
        expect(
            "B-ko. '삭제' over pre-tokenized '오래된 파일 삭제'", await r.keys(ft, t="삭제"), ["kr"]
        )
        expect("B-ko. '삭제하다' (not tokenized)", await r.keys(ft, t="삭제하다"), [])
        named = (
            "SHOW {kind} YIELD name WHERE toLower(name) CONTAINS 'embed' OR "
            "toLower(name) CONTAINS 'genai' OR toLower(name) CONTAINS 'encode' RETURN name LIMIT 50"
        )
        expect(
            "B-proc. procedures named *embed*/*genai*/*encode*",
            await r.keys(named.format(kind="PROCEDURES")),
            [],
        )
        expect(
            "B-proc. functions named *embed*/*genai*/*encode*",
            await r.keys(named.format(kind="FUNCTIONS")),
            [],
        )
        counts = [
            await r.keys(f"SHOW {k} YIELD name RETURN count(*) LIMIT 1")
            for k in ("PROCEDURES", "FUNCTIONS")
        ]
        print(f"     (searched {counts[0][0]} procedures and {counts[1][0]} functions)")

        # ya is vector rank 0 and full-text rank 1 (longer tokens), yb the reverse:
        # equal fused scores. yb was created first, so the fused order alone puts it
        # first; the fixed statement's ORDER BY s DESC, key must put ya first.
        tie = (
            "SEARCH d IN (COMBINE (VECTOR INDEX sd_vec FOR $q LIMIT 10, "
            "FULLTEXT INDEX sd_text FOR $t LIMIT 10) USING WRRF LIMIT 2) SCORE AS s "
        )
        both = fused((0, 1), (1, 1))
        expect(
            "B-wrrf. equal fused scores, no ORDER BY: entity id (creation) order",
            await r.rows(
                head + tie + "RETURN d.key, s LIMIT 2", p="fixture:A", q=vec((20, 1)), t="tiezz"
            ),
            [["yb", both], ["ya", both]],
        )
        expect(
            "B-wrrf. equal fused scores under the fixed statement's ORDER BY s DESC, key",
            await r.rows(
                head + tie + "RETURN d.key AS key, s ORDER BY s DESC, key LIMIT 2",
                p="fixture:A",
                q=vec((20, 1)),
                t="tiezz",
            ),
            [["ya", both], ["yb", both]],
        )

        write(driver, "MATCH (st:SearchIndexState) DELETE st")
        await r.until("OPTIONAL MATCH (st:SearchIndexState) RETURN count(st) LIMIT 1", [[0]])
        expect(
            "B-state. documents and indexes kept, state deleted: search",
            await r.rows(plain, p="fixture:A", q=E0, t="stale"),
            [],
        )
        expect(
            "B-state. the same statement without the state guard finds the documents",
            await r.rows(
                plain.replace(head, "MATCH (d:SearchDoc) "), p="fixture:A", q=E0, t="stale"
            ),
            [
                ["c1", fused((0, 1), (0, 1))],
                ["c2", fused((1, 1), (1, 1))],
                ["c3", fused((2, 1))],
                ["tb", fused((3, 1))],
                ["ta", fused((4, 1))],
            ],
        )

        print("-- B. toolgraph reset")
        counts = (
            "OPTIONAL MATCH (d:SearchDoc) WITH count(d) AS a "
            "OPTIONAL MATCH (st:SearchIndexState) RETURN a, count(st) AS b LIMIT 1"
        )
        write(driver, "CREATE (:SearchIndexState {generation: 2, provider_id: 'fixture:A'})")
        expect(
            "B-reset. reader before reset: SearchDoc, state",
            await r.until(counts, [[len(STAGED), 1]]),
            [[len(STAGED), 1]],
        )
        write(driver, "MATCH (n) WITH n LIMIT 10000 DETACH DELETE n RETURN count(n) AS deleted")
        expect(
            "B-reset. writer after reset: SearchDoc, state",
            write(driver, counts),
            [{"a": 0, "b": 0}],
        )
        expect(
            "B-reset. reader after reset: SearchDoc, state",
            await r.until(counts, [[0, 0]]),
            [[0, 0]],
        )
        expect(
            "B-reset. the same search without the state guard after reset",
            await r.rows(
                plain.replace(head, "MATCH (d:SearchDoc) "), p="fixture:A", q=E0, t="stale"
            ),
            [],
        )
        expect(
            "B-reset. indexes after deleting every node",
            write(
                driver,
                "SHOW INDEXES YIELD name WHERE name STARTS WITH 'sd_' RETURN name ORDER BY name",
            ),
            [{"name": "sd_text"}, {"name": "sd_vec"}],
        )
        expect(
            "B-reset. IF NOT EXISTS with 8 dimensions is accepted",
            write(driver, VEC_DDL.format(gen="", dims=8)),
            [],
        )
        expect(
            "B-reset. the index keeps 1536 dimensions",
            write(
                driver,
                "SHOW INDEXES YIELD name, options WHERE name = 'sd_vec' "
                "RETURN options.indexConfig.`vector.dimensions` AS dims",
            ),
            [{"dims": D}],
        )
        expect(
            "B-reset. search after reset",
            await r.rows(plain, p="fixture:A", q=E0, t="stale"),
            [],
        )

    await with_reader(pair, reads)


# ---------------------------------------------------------------- store C
def generation(prefix: str, n: int) -> list[dict]:
    """``n`` documents, all matching 'stale', each with its own vector, key order."""
    return [
        {"key": f"{prefix}{i:03d}", "tokens": "stale file", "emb": vec((0, 1), (10 + i, 0.5))}
        for i in range(n)
    ]


def replace(driver, docs: list[dict], gen: int) -> str:
    """Delete every SearchDoc, create ``docs``, stamp the state; one write tx."""
    pid = secrets.token_hex(8)

    def tx(t):
        t.run("MATCH (o:SearchDoc) DETACH DELETE o").consume()
        t.run(
            "UNWIND $docs AS doc CREATE (:SearchDoc {key: doc.key, tokens: doc.tokens, "
            "emb: vector(doc.emb, 1536, FLOAT32)})",
            docs=docs,
        ).consume()
        t.run(
            "MATCH (st:SearchIndexState) SET st.generation = $g, st.publish_id = $pid",
            g=gen,
            pid=pid,
        ).consume()

    with driver.session() as session:
        session.execute_write(tx)
    return pid


class InjectedFailure(Exception):
    pass


def publish_once(driver, docs: list[dict], pid: str, fail: str | None = None) -> str:
    """The v9 single publish: only into a store with no SearchDoc and no state."""

    def tx(t):
        counts = t.run(
            "OPTIONAL MATCH (d:SearchDoc) WITH count(d) AS docs "
            "OPTIONAL MATCH (st:SearchIndexState) RETURN docs, count(st) AS states"
        ).single()
        if (counts["docs"], counts["states"]) != (0, 0):
            raise InjectedFailure(f"store already published: {dict(counts)}")
        t.run(
            "UNWIND $docs AS doc CREATE (:SearchDoc {key: doc.key, tokens: doc.tokens, "
            "emb: vector(doc.emb, 1536, FLOAT32)})",
            docs=docs,
        ).consume()
        if fail == "after create":
            raise InjectedFailure(fail)
        t.run(
            "CREATE (:SearchIndexState {generation: 1, provider_id: 'fixture:A', "
            "publish_id: $pid})",
            pid=pid,
        ).consume()
        if fail == "after state":
            raise InjectedFailure(fail)

    try:
        with driver.session() as session:
            session.execute_write(tx)
    except InjectedFailure as exc:
        return f"raised: {str(exc).split(':')[0]}"
    return "published"


VISIBLE = {
    "vector": "SEARCH d IN (VECTOR INDEX sd_vec FOR $q LIMIT $n)",
    "full-text": "SEARCH d IN (FULLTEXT INDEX sd_text FOR '*' LIMIT $n)",
    "combine": "SEARCH d IN (COMBINE (VECTOR INDEX sd_vec FOR $q LIMIT $n, "
    "FULLTEXT INDEX sd_text FOR $t LIMIT $n) USING WRRF LIMIT $n)",
}


async def views(r: Reader, n: int) -> dict[str, tuple]:
    """Per source: (publish ids, sorted keys) as one statement saw them."""
    out = {}
    for name, search in VISIBLE.items():
        rows = await r.rows(
            STATE + "WITH st MATCH (d:SearchDoc) " + search + " SCORE AS s "
            "RETURN st.publish_id AS pid, d.key AS k LIMIT $n",
            p="fixture:A",
            q=E0,
            t="stale",
            n=n,
        )
        if isinstance(rows, tuple):
            out[name] = rows
        else:
            out[name] = (sorted({pid for pid, _ in rows}), sorted(k for _, k in rows))
    return out


async def await_publish(r: Reader, n: int, before: tuple, after: tuple, tries: int = 400):
    """Poll until every source shows ``after``; return (polls or None, odd views seen)."""
    odd = []
    for polls in range(1, tries + 1):
        seen = await views(r, n)
        odd += [(name, v) for name, v in seen.items() if v not in (before, after)]
        if all(v == after for v in seen.values()):
            return polls, odd
    return None, odd


def keys_of(docs: list[dict]) -> list[str]:
    return [d["key"] for d in docs]


async def store_c(pair, driver) -> None:
    print("-- C. publication by direct replacement")
    write(driver, VEC_DDL.format(gen="", dims=D))
    write(
        driver, "CREATE FULLTEXT INDEX sd_text IF NOT EXISTS FOR (d:SearchDoc) ON EACH [d.tokens]"
    )
    write(driver, "CREATE (:SearchIndexState {generation: 0, provider_id: 'fixture:A'})")
    n = 6
    sets = {"a": generation("a", n), "b": generation("b", n)}

    async def reads(r: Reader) -> None:
        pid = replace(driver, sets["a"], 1)
        first = ([pid], keys_of(sets["a"]))
        polls, odd = await await_publish(r, n, ([], []), first)
        expect(
            "C. first publish: visible on every source, nothing odd",
            (polls is not None, odd),
            (True, []),
        )
        polls_seen, odd_seen, before = [], [], first
        for gen in range(2, 22):
            prefix = "b" if gen % 2 == 0 else "a"
            after = ([replace(driver, sets[prefix], gen)], keys_of(sets[prefix]))
            polls, odd = await await_publish(r, n, before, after)
            polls_seen.append(polls)
            odd_seen += odd
            before = after
        expect(
            "C. 20 publishes of 6 documents: every one became visible",
            [p for p in polls_seen if p is None],
            [],
        )
        expect(
            "C. 20 publishes: polls that were neither the old nor the new whole set", odd_seen, []
        )
        print(f"     (polls until visible: {polls_seen})")

        big = 200
        sets["c"] = generation("c", big)
        start = time.monotonic()
        after = ([replace(driver, sets["c"], 100)], keys_of(sets["c"]))
        published = time.monotonic()
        polls, odd = await await_publish(r, big, before, after)
        visible = time.monotonic()
        expect(
            "C. 6 -> 200 documents: visible on every source, nothing odd",
            (polls is not None, odd),
            (True, []),
        )
        print(
            f"     (6 -> 200 documents: publish tx {published - start:.2f}s, "
            f"reader caught up {visible - published:.2f}s later after {polls} poll(s))"
        )

    await with_reader(pair, reads)


async def unguarded(r: Reader, n: int) -> dict:
    """What the reader holds, read without the state guard: counts and each source's keys."""
    out = {
        "counts": await r.rows(
            "OPTIONAL MATCH (d:SearchDoc) WITH count(d) AS a "
            "OPTIONAL MATCH (st:SearchIndexState) RETURN a, count(st) AS b LIMIT 1"
        )
    }
    for name, search in VISIBLE.items():
        out[name] = sorted(
            await r.keys(
                "MATCH (d:SearchDoc) " + search + " SCORE AS s RETURN d.key LIMIT $n",
                q=E0,
                t="stale",
                n=n,
            )
        )
    return out


async def store_d(pair, driver) -> None:
    print("-- D. the v9 single publish into an empty store")
    write(driver, VEC_DDL.format(gen="", dims=D))
    write(
        driver, "CREATE FULLTEXT INDEX sd_text IF NOT EXISTS FOR (d:SearchDoc) ON EACH [d.tokens]"
    )
    docs = generation("d", 200)
    empty = ([], [])

    async def reads(r: Reader) -> None:
        nothing = {"counts": [[0, 0]], **{name: [] for name in VISIBLE}}
        for point in ("after create", "after state"):
            expect(
                f"D. a publish of 200 documents that raises {point}",
                publish_once(driver, docs, "p0", fail=point),
                f"raised: {point}",
            )
            expect(
                f"D. writer after the publish that raised {point}: SearchDoc, state",
                write(
                    driver,
                    "OPTIONAL MATCH (d:SearchDoc) WITH count(d) AS a "
                    "OPTIONAL MATCH (st:SearchIndexState) RETURN a, count(st) AS b",
                ),
                [{"a": 0, "b": 0}],
            )
            seen = []
            for _ in range(20):
                seen.append(await unguarded(r, 200))
                await asyncio.sleep(0.02)
            expect(
                f"D. reader after the publish that raised {point}, 20 polls without the "
                "state guard: no document, no state, every source empty",
                [v for v in seen if v != nothing],
                [],
            )
        start = time.monotonic()
        expect("D. single publish of 200 documents", publish_once(driver, docs, "p1"), "published")
        published = time.monotonic()
        polls, odd = await await_publish(r, 200, empty, (["p1"], keys_of(docs)))
        visible = time.monotonic()
        expect(
            "D. 200 documents: visible on every source, nothing odd",
            (polls is not None, odd),
            (True, []),
        )
        print(
            f"     (0 -> 200 documents: publish tx {published - start:.2f}s, "
            f"reader caught up {visible - published:.2f}s later after {polls} poll(s))"
        )
        expect(
            "D. a second publish into the same store is refused",
            publish_once(driver, generation("e", 3), "p2"),
            "raised: store already published",
        )
        expect(
            "D. control: the same unguarded read sees the published documents",
            await unguarded(r, 200),
            {"counts": [[200, 1]], **{name: keys_of(docs) for name in VISIBLE}},
        )
        expect(
            "D. reader still shows p1 after the refusal",
            await views(r, 200),
            {k: (["p1"], keys_of(docs)) for k in VISIBLE},
        )

    await with_reader(pair, reads)


def run(scratch: Path, name: str, body) -> None:
    password = secrets.token_urlsafe(24)
    bolt, mcp = free_port(), free_port()
    with relate_server.relate_pair(
        scratch / name, bolt_port=bolt, mcp_port=mcp, password=password
    ) as pair:
        with neo4j.GraphDatabase.driver(pair.bolt_uri, auth=("neo4j", password)) as driver:
            asyncio.run(body(pair, driver))


def main(scratch: Path) -> None:
    scratch.mkdir(parents=True, exist_ok=True)
    run(scratch, "store-a", store_a)
    run(scratch, "store-b", store_b)
    run(scratch, "store-c", store_c)
    run(scratch, "store-d", store_d)
    print("RESULT:", "PASS" if not FAILURES else f"FAIL ({', '.join(FAILURES)})")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).resolve())
