"""Probe: which change fixes cross-language tool search, from the committed fixture on Relate.

The experiment behind C12, moved here from a scratch run. For each tokenizer
(``base``: kiwi content morphemes as before C12; ``clean``: the committed
``preflight.tokens.Tokenizer``, which also cleans English words) it publishes
the real fixture tools on a fresh Relate pair and reads, per case in
``spikes/recall_cases.yaml``, four rankings through the reader's
``read_cypher``: the vector source for the query and for its translation, and
the full-text source for each. Each source is read alone, LIMIT 20.

The variants are fused here with the WRRF formula spike g matched against
Relate (``weight / (60 + rank)``, rank 1-based, ties by key):

- vector, full-text         one source alone, the query only;
- combine w                 the query's two sources, full-text weight w;
- dual vector               the query's and the translation's vector sources;
- dual combine w            all four, full-text weight w (``search_tools`` with
                            a translation is ``dual combine 1``).

Relate's own four-source ``COMBINE`` (``search`` with the translation) is read
too and compared with ``dual combine 1``, key order only. Each tokenizer's
documents are printed. Credential-free, path-free lines only.

Run: .venv/bin/python -I spikes/probe_crosslang.py <scratch-dir>
"""

from __future__ import annotations

import asyncio
import importlib.util
import secrets
import sys
from pathlib import Path

import neo4j

from preflight.embeddings import ProviderSpec
from preflight.paths import DB_USER, REPO
from preflight.pipeline import prepare_graph
from preflight.relate_server import relate_pair
from preflight.resources import load_table
from preflight.search_index import (
    TEXT_INDEX,
    VECTOR_INDEX,
    SearchIndexError,
    _read,
    search,
    wait_visible,
)
from preflight.tokens import CONTENT_TAGS, Tokenizer

_spec = importlib.util.spec_from_file_location("probe_recall", REPO / "spikes" / "probe_recall.py")
probe_recall = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe_recall)

_GUARD = "MATCH (st:SearchIndexState) WHERE st.provider_id = $p WITH st MATCH (d:SearchDoc) "
_TAIL = " SCORE AS s RETURN d.key AS key, s ORDER BY s DESC, key LIMIT 20"
_VECTOR = _GUARD + f"SEARCH d IN (VECTOR INDEX {VECTOR_INDEX} FOR $q LIMIT 20)" + _TAIL
_TEXT = _GUARD + f"SEARCH d IN (FULLTEXT INDEX {TEXT_INDEX} FOR $t LIMIT 20)" + _TAIL


class BaseTokenizer(Tokenizer):
    """The tokens before C12: content morphemes, English words exactly as kiwi gives them."""

    policy = "kiwi-content-v0"

    def tokens(self, text: str) -> str:
        return " ".join(
            t.form for t in self._kiwi.tokenize(text) if t.tag.split("-")[0] in CONTENT_TAGS
        )


def fuse(rankings: list[tuple[list[str], float]]) -> list[str]:
    score: dict[str, float] = {}
    for keys, weight in rankings:
        for rank, key in enumerate(keys, start=1):
            score[key] = score.get(key, 0.0) + weight / (60 + rank)
    return [k for k, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))]


VARIANTS = {
    "vector": lambda r: r["vq"],
    "full-text": lambda r: r["fq"],
    "combine 1": lambda r: fuse([(r["vq"], 1), (r["fq"], 1)]),
    "combine 0.5": lambda r: fuse([(r["vq"], 1), (r["fq"], 0.5)]),
    "combine 0.25": lambda r: fuse([(r["vq"], 1), (r["fq"], 0.25)]),
    "dual vector": lambda r: fuse([(r["vq"], 1), (r["vt"], 1)]),
    "dual combine 1": lambda r: fuse([(r["vq"], 1), (r["vt"], 1), (r["fq"], 1), (r["ft"], 1)]),
    "dual combine 0.5": lambda r: fuse(
        [(r["vq"], 1), (r["vt"], 1), (r["fq"], 0.5), (r["ft"], 0.5)]
    ),
}


async def rankings(reader, tokenizer, provider, cases: list[dict]) -> dict[str, dict]:
    async def keys(statement, **params):
        rows = await _read(reader, statement, {"p": provider.provider_id, **params})
        if isinstance(rows, str):
            raise SearchIndexError(rows)
        return [r["key"] for r in rows]

    out = {}
    for case in cases:
        q, t = case["query"], case["translation"]
        q_vec, t_vec = provider.embed([q, t])
        found = await search(reader, tokenizer, provider, q, 20, t)
        out[case["id"]] = {
            "vq": await keys(_VECTOR, q=q_vec),
            "vt": await keys(_VECTOR, q=t_vec),
            "fq": await keys(_TEXT, t=tokenizer.tokens(q).lower()),
            "ft": await keys(_TEXT, t=tokenizer.tokens(t).lower()),
            "relate": [r["key"] for r in found["results"]],
        }
    return out


def _line(label: str, group: list[dict], ranked: dict, name: str) -> str:
    ranks = []
    for case in group:
        keys = VARIANTS[name](ranked[case["id"]])
        ranks.append(keys.index(case["key"]) + 1 if case["key"] in keys else None)
    hit1 = sum(1 for x in ranks if x == 1)
    hit3 = sum(1 for x in ranks if x is not None and x <= 3)
    mrr = sum(1 / x for x in ranks if x is not None) / len(ranks)
    return f"{label} {hit1}/{len(ranks)} {hit3}/{len(ranks)} {mrr:.3f}"


def render(name: str, docs: list[tuple[str, str]], ranked: dict, cases: list[dict]) -> list[str]:
    lines = [f"== tokenizer {name}"]
    lines += [f"   doc {key.removeprefix('fixture::')}: {tokens}" for key, tokens in docs]
    agree = sum(
        1 for c in cases if ranked[c["id"]]["relate"] == VARIANTS["dual combine 1"](ranked[c["id"]])
    )
    lines.append(
        f"   relate four-source COMBINE == dual combine 1 (key order): {agree}/{len(cases)}"
    )
    lines.append("   variant           all (hit@1 hit@3 MRR)  cross              same")
    groups = (
        ("all", cases),
        ("cross", [c for c in cases if c["cross"]]),
        ("same", [c for c in cases if not c["cross"]]),
    )
    for variant in VARIANTS:
        cells = "  ".join(_line(label, g, ranked, variant) for label, g in groups)
        lines.append(f"   {variant:<17} {cells}")
    for case in cases:
        r = ranked[case["id"]]
        short = {k: [x.removeprefix("fixture::") for x in r[k]] for k in ("vq", "vt", "fq", "ft")}
        lines.append(f"   {case['id']} " + " ".join(f"{k}={v}" for k, v in short.items()))
    return lines


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: probe_crosslang.py <scratch-dir>")
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        sys.exit("the scratch directory must be empty")
    spec = ProviderSpec("fixture")
    provider, cases = spec.build(), probe_recall.load_cases()
    lines = [f"provider: {provider.provider_id}", f"cases: {len(cases)} (spikes/recall_cases.yaml)"]
    clean = Tokenizer()
    for name, tokenizer in (("base", BaseTokenizer()), ("clean", clean)):
        password = secrets.token_urlsafe(24)
        with relate_pair(
            root / name / "store",
            bolt_port=probe_recall._free_port(),
            mcp_port=probe_recall._free_port(),
            password=password,
        ) as pair:
            with neo4j.GraphDatabase.driver(pair.bolt_uri, auth=(DB_USER, password)) as driver:
                pub = prepare_graph(
                    workdir=root / name,
                    bolt_port=pair.bolt_port,
                    password=password,
                    driver=driver,
                    table=load_table(),
                    provider=spec,
                    tokenizer=tokenizer,
                ).publication
                records, _, _ = driver.execute_query(
                    "MATCH (d:SearchDoc) RETURN d.key AS key, d.tokens AS tokens ORDER BY key"
                )
                docs = [(r["key"], r["tokens"]) for r in records]

                async def body(reader, tokenizer=tokenizer, pub=pub):
                    await wait_visible(reader, pub)
                    return await rankings(reader, tokenizer, provider, cases)

                ranked = asyncio.run(probe_recall._with_reader(pair, body))
        lines += [""] + render(name, docs, ranked, cases)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
