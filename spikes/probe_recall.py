"""Probe: the recall table, from the committed embedding fixture on a real Relate pair.

For each case in ``spikes/recall_cases.yaml`` (a task sentence and the one
fixture tool that does it, written before any embedding was recorded, and a
hand-written translation of it) this measures the rank of that tool under four
searches over the published index of the real fixture tools:

- vector     the vector source alone (the query's embedding);
- full-text  the full-text source alone (the query's kiwi tokens, lowercased);
- combine    what ``search_tools`` runs without a translation:
             ``preflight.search_index.search`` with its default k, both sources
             fused by ``COMBINE ... USING WRRF``;
- +translation  what ``search_tools`` runs with the case's translation: the
             query's and the translation's vector and full-text sources, four
             fused by the same ``COMBINE``.

A rank is 1-based in score order (ties by key); ``-`` means the search did not
return the tool at all. ``combine #1`` and ``+tr #1`` are the tools
``search_tools`` puts first without and with the translation.
The summary gives hit@1, hit@3 and the mean reciprocal rank (a missing tool
counts 0) over all cases, the cases whose language differs from the tool
description's (``cross``), and the rest. The index holds five
tools, so hit@3 is a weak bar; the table is evidence about this demo's five
descriptions, not a benchmark.

The same pipeline, provider and statements run in ``tests/test_search_index.py``,
which compares its output with ``spikes/results/recall.txt`` line by line.

Run: .venv/bin/python -I spikes/probe_recall.py <scratch-dir>
Prints credential-free, path-free lines only.
"""

from __future__ import annotations

import asyncio
import base64
import secrets
import socket
import sys
from pathlib import Path

import neo4j
import yaml
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from preflight.embeddings import ProviderSpec
from preflight.paths import DB_USER, REPO
from preflight.pipeline import prepare_graph
from preflight.relate_server import relate_pair
from preflight.resources import load_table
from preflight.search_index import (
    MAX_K,
    TEXT_INDEX,
    VECTOR_INDEX,
    SearchIndexError,
    _read,
    search,
    wait_visible,
)
from preflight.search_server import DEFAULT_K
from preflight.tokens import Tokenizer

CASES = REPO / "spikes" / "recall_cases.yaml"
SOURCES = ("vector", "full-text", "combine", "+translation")
_GUARD = "MATCH (st:SearchIndexState) WHERE st.provider_id = $p WITH st MATCH (d:SearchDoc) "
_TAIL = " SCORE AS s RETURN d.key AS key, s ORDER BY s DESC, key LIMIT $k"
_ALONE = {
    "vector": _GUARD + f"SEARCH d IN (VECTOR INDEX {VECTOR_INDEX} FOR $q LIMIT $k)" + _TAIL,
    "full-text": _GUARD + f"SEARCH d IN (FULLTEXT INDEX {TEXT_INDEX} FOR $t LIMIT $k)" + _TAIL,
}


def load_cases(path: Path = CASES) -> list[dict]:
    cases = yaml.safe_load(path.read_text("utf-8"))["cases"]
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("recall case ids must be unique")
    return cases


def _rank(keys: list[str], key: str) -> int | None:
    return keys.index(key) + 1 if key in keys else None


async def _alone(reader, name: str, params: dict) -> list[str]:
    rows = await _read(reader, _ALONE[name], params)
    if isinstance(rows, str):
        raise SearchIndexError(f"{name} read failed: {rows}")
    return [r["key"] for r in rows]


async def measure(reader, tokenizer, provider, cases: list[dict]) -> list[dict]:
    """One row per case, with each source's rank for the case's key and its first key."""
    out = []
    for case in cases:
        params = {
            "p": provider.provider_id,
            "q": provider.embed([case["query"]])[0],
            "t": tokenizer.tokens(case["query"]).lower(),
            "k": MAX_K,
        }
        ranked = {name: await _alone(reader, name, params) for name in _ALONE}
        body = await search(reader, tokenizer, provider, case["query"], DEFAULT_K)
        ranked["combine"] = [r["key"] for r in body["results"]]
        body = await search(
            reader, tokenizer, provider, case["query"], DEFAULT_K, case["translation"]
        )
        ranked["+translation"] = [r["key"] for r in body["results"]]
        out.append(
            {
                "id": case["id"],
                "cross": bool(case["cross"]),
                "key": case["key"],
                "query": case["query"],
                "ranks": {name: _rank(ranked[name], case["key"]) for name in SOURCES},
                "first": {name: ranked[name][0] if ranked[name] else None for name in SOURCES},
            }
        )
    return out


def _short(key: str | None) -> str:
    return "-" if key is None else key.removeprefix("fixture::")


def _summary(rows: list[dict], name: str) -> str:
    ranks = [r["ranks"][name] for r in rows]
    hit1 = sum(1 for x in ranks if x == 1)
    hit3 = sum(1 for x in ranks if x is not None and x <= 3)
    mrr = sum(1 / x for x in ranks if x is not None) / len(ranks)
    return f"hit@1 {hit1:2d}/{len(ranks)}  hit@3 {hit3:2d}/{len(ranks)}  MRR {mrr:.3f}"


def render(rows: list[dict], provider_id: str) -> str:
    lines = [
        f"provider: {provider_id}",
        f"cases: {len(rows)} (spikes/recall_cases.yaml); combine k={DEFAULT_K}",
        "",
        "id  cross  vector  full-text  combine  +translation  key             "
        "combine #1      +tr #1          query",
    ]

    def cell(x):
        return "-" if x is None else str(x)

    for r in rows:
        v, f, c, t = (cell(r["ranks"][n]) for n in SOURCES)
        cross = "yes" if r["cross"] else "no"
        key, first, first_t = (
            _short(x) for x in (r["key"], r["first"]["combine"], r["first"]["+translation"])
        )
        lines.append(
            f"{r['id']:<3} {cross:<6} {v:<7} {f:<10} {c:<8} {t:<13} {key:<15} {first:<15} "
            f"{first_t:<15} {r['query']}"
        )
    groups = (
        ("all", rows),
        ("cross", [r for r in rows if r["cross"]]),
        ("same", [r for r in rows if not r["cross"]]),
    )
    for label, group in groups:
        lines.append("")
        lines.append(f"{label} ({len(group)} cases)")
        for name in SOURCES:
            lines.append(f"  {name:<13} {_summary(group, name)}")
    return "\n".join(lines) + "\n"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _with_reader(pair, body):
    auth = base64.b64encode(f"{DB_USER}:{pair.password}".encode()).decode()
    headers = {"Authorization": "Basic " + auth}
    async with streamablehttp_client(pair.mcp_url, headers=headers) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await body(session)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: probe_recall.py <scratch-dir>")
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        sys.exit("the scratch directory must be empty")
    spec = ProviderSpec("fixture")
    provider, tokenizer = spec.build(), Tokenizer()
    password = secrets.token_urlsafe(24)
    with relate_pair(
        root / "store", bolt_port=_free_port(), mcp_port=_free_port(), password=password
    ) as pair:
        with neo4j.GraphDatabase.driver(pair.bolt_uri, auth=(DB_USER, password)) as driver:
            pub = prepare_graph(
                workdir=root,
                bolt_port=pair.bolt_port,
                password=password,
                driver=driver,
                table=load_table(),
                provider=spec,
                tokenizer=tokenizer,
            ).publication

            async def body(reader):
                await wait_visible(reader, pub)
                return await measure(reader, tokenizer, provider, load_cases())

            rows = asyncio.run(_with_reader(pair, body))
    print(render(rows, provider.provider_id), end="")


if __name__ == "__main__":
    main()
