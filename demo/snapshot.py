"""The committed Relate store ``demo/store.rl``: the graph a replay leaves behind.

    .venv/bin/python -I -m demo.snapshot write <workdir>   # copy <workdir>/store over demo/store.rl
    .venv/bin/python -I -m demo.snapshot check <workdir>   # exit 1 unless the two graphs match
    .venv/bin/python -I -m demo.snapshot vectors           # write demo/query-vectors.json

``<workdir>`` is the work directory of a finished replay (``scripts/replay
--workdir DIR``). The copy is ``relate clone`` into a single-file bundle of the
graph as of the replay's last commit, with the four values below replaced by
fixed placeholders. When the replay's servers stop, the store
is checkpointed and its WAL holds no record (8 bytes); a value deleted before a
checkpoint is in neither the store nor its clone (measured with markers:
spikes/results/store-inspect.txt).

Two replays leave the same graph except for four values that toolgraph and the
search index draw fresh on every run (measured: spikes/results/store-inspect.txt);
:func:`graph_dump` replaces those with ``"<volatile>"`` and compares every other
node and relationship property exactly, vectors included.

Together the two are why the committed file's graph holds nothing private (its
node and relationship properties; Relate's own storage metadata, such as the
names of its data files, is not compared). The four run-drawn values are not
in it: :func:`write` replaces them with the constants in :data:`PLACEHOLDER`,
and a test checks them exactly. Every other value was
compared with a run that drew its own server password and approval key and had
its own work directory, and in CI ran on Linux under another user while the
file was written on macOS (tests/test_replay_e2e.py); a value derived from any
of those, in any encoding, differs and fails the comparison. Lists of path or
secret patterns were tried first and dropped: each review round found another
form they missed, and a shape check of the four values let a key pass as a
UUID plus a hex id.

``demo/query-vectors.json`` is the second committed file: the two embeddings a
hybrid search on the store needs as JSON numbers, which the Relate CLI can read
with ``--fetch-params`` (README: Where the data lives). ``vectors`` writes it
from ``fixtures/embeddings.json`` alone and takes no work directory.

Both files follow the embedding fixture. After it is recorded again, in this
order: a new ``scripts/replay --workdir DIR``, ``write DIR``, ``vectors``.
``write`` copies whatever store it is given, and ``check`` compares the file
with that same store, so neither notices a work directory from before the
recording; the tests do, each file against the current fixture
(tests/test_replay_e2e.py for the store, tests/test_store_snapshot.py for the
vectors).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from preflight.paths import RELATE_BIN, REPO, os_env

SNAPSHOT = REPO / "demo" / "store.rl"
QUERY_VECTORS = REPO / "demo" / "query-vectors.json"
# The Korean request of the replay's ko-search conversation and the translation
# its model turn passes to search_tools (demo/replays/cleanup.yaml, call-k1).
QUERY = "백업 파일 지워서 공간 좀 확보해 줘"
TRANSLATION = "delete the backup files to free up some space"

# (label, property) pairs that differ between two replays of the same file, and
# the constant each is replaced with in the committed file. One node carries each.
_EPOCH = "1970-01-01T00:00:00.000000Z"
PLACEHOLDER = {
    ("GraphMeta", "instance_id"): "00000000-0000-0000-0000-000000000000",  # toolgraph, per store
    ("GraphMeta", "updated_at"): _EPOCH,  # toolgraph: time of the last ingest
    ("MCPServer", "last_crawled_at"): _EPOCH,  # toolgraph: time of the crawl
    ("SearchIndexState", "publish_id"): "0" * 32,  # preflight.search_index, per publication
}
VOLATILE = frozenset(PLACEHOLDER)
MASK = "<volatile>"

_NODES = "MATCH (n) RETURN labels(n) AS labels, properties(n) AS props"
_RELS = (
    "MATCH (a)-[r]->(b) RETURN labels(a) AS a_labels, properties(a) AS a_props, "
    "type(r) AS type, properties(r) AS props, labels(b) AS b_labels, properties(b) AS b_props"
)


def query(store: Path, statement: str) -> list[dict]:
    """Rows of one read-only statement on ``store``, opened directly (no server)."""
    out = subprocess.run(
        [str(RELATE_BIN), "query", "--database", str(store), "--read-only", "--jsonl", statement],
        capture_output=True,
        text=True,
        env=os_env(),
        check=False,
    )
    if out.returncode != 0:
        raise RuntimeError(f"relate query failed ({out.returncode}): {out.stderr.strip()[:500]}")
    # a row ends at a line feed only (str.splitlines also cuts at U+2028 and U+0085,
    # which Relate writes inside a string as they are)
    return [json.loads(line) for line in out.stdout.split("\n") if line.strip()]


def _masked(labels: list[str], props: dict) -> dict:
    return {
        k: MASK if any((label, k) in VOLATILE for label in labels) else v for k, v in props.items()
    }


def _canon(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


class AmbiguousGraph(ValueError):
    """Two nodes with the same labels and (masked) properties."""


def graph_dump(store: Path) -> dict:
    """Every node and relationship of ``store`` as sorted canonical JSON strings.

    A relationship row names its endpoints by their labels and properties, so
    that is a node's identity here; a graph with two nodes alike in both is
    refused, since its edges could be rewired without changing the dump.
    """
    nodes = sorted(
        _canon({"labels": sorted(r["labels"]), "props": _masked(r["labels"], r["props"])})
        for r in query(store, _NODES)
    )
    twins = [row for row, n in Counter(nodes).items() if n > 1]
    if twins:
        raise AmbiguousGraph(f"{len(twins)} node rows occur more than once: {twins[0][:300]}")
    rels = sorted(
        _canon(
            {
                "from": {
                    "labels": sorted(r["a_labels"]),
                    "props": _masked(r["a_labels"], r["a_props"]),
                },
                "type": r["type"],
                "props": r["props"],
                "to": {
                    "labels": sorted(r["b_labels"]),
                    "props": _masked(r["b_labels"], r["b_props"]),
                },
            }
        )
        for r in query(store, _RELS)
    )
    return {"nodes": nodes, "relationships": rels}


def differences(a: dict, b: dict) -> list[str]:
    """Rows present in one dump and not the other, labelled by side."""
    out = []
    for part in ("nodes", "relationships"):
        left, right = Counter(a[part]), Counter(b[part])
        out += [
            f"{part} only in the first: {row[:300]}" for row in sorted((left - right).elements())
        ]
        out += [
            f"{part} only in the second: {row[:300]}" for row in sorted((right - left).elements())
        ]
    return out


def placeholders(store: Path) -> dict[tuple[str, str], list]:
    """The values each (label, property) of :data:`PLACEHOLDER` has in ``store``, per node."""
    return {
        (label, prop): [r["v"] for r in query(store, f"MATCH (n:{label}) RETURN n.{prop} AS v")]
        for label, prop in PLACEHOLDER
    }


def _relate(*args: str) -> None:
    out = subprocess.run(
        [str(RELATE_BIN), *args], capture_output=True, text=True, env=os_env(), check=False
    )
    if out.returncode != 0:
        raise SystemExit(f"relate {args[0]} failed ({out.returncode}): {out.stderr.strip()[:500]}")


def write(workdir: Path, dest: Path = SNAPSHOT) -> None:
    """Copy ``workdir/store`` with :data:`PLACEHOLDER` set into a new bundle, then over ``dest``."""
    store = workdir / "store"
    if not store.is_dir():
        raise SystemExit(f"{store} is not a store directory; run scripts/replay --workdir first")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work, staged = Path(tmp) / "work", Path(tmp) / dest.name
        _relate("clone", str(store), str(work))
        for (label, prop), value in PLACEHOLDER.items():
            _relate(
                "query",
                "--database",
                str(work),
                f"MATCH (n:{label}) SET n.{prop} = {json.dumps(value)}",
            )
        _relate("clone", str(work), str(staged))
        diff = differences(graph_dump(store), graph_dump(staged))
        if diff:
            raise SystemExit("the copy differs from its source:\n" + "\n".join(diff))
        expected = {pair: [value] for pair, value in PLACEHOLDER.items()}
        if placeholders(staged) != expected:
            raise SystemExit(f"placeholders not set as expected: {placeholders(staged)}")
        os.replace(staged, dest)


def query_vectors_text() -> str:
    """The whole of ``demo/query-vectors.json``: the two recorded embeddings, as numbers."""
    # imported here: write and check read no embedding and need none of its dependencies
    from preflight.embeddings import DIMENSIONS, FIXTURE_FILE, MODEL, FixtureProvider

    query, translation = FixtureProvider(FIXTURE_FILE).embed([QUERY, TRANSLATION])
    doc = {
        "model": MODEL,
        "dimensions": DIMENSIONS,
        "query": {"text": QUERY, "vector": query},
        "translation": {"text": TRANSLATION, "vector": translation},
    }
    return json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n"


def write_query_vectors(dest: Path = QUERY_VECTORS) -> None:
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / dest.name
        staged.write_text(query_vectors_text(), encoding="utf-8")
        os.replace(staged, dest)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args == ["vectors"]:
        from preflight.embeddings import FIXTURE_FILE  # as in query_vectors_text

        write_query_vectors()
        print(f"wrote {QUERY_VECTORS.relative_to(REPO)} from {FIXTURE_FILE.relative_to(REPO)}")
        return 0
    if len(args) != 2 or args[0] not in ("write", "check"):
        print(
            "usage: python -I -m demo.snapshot write|check <replay workdir>\n"
            "       python -I -m demo.snapshot vectors",
            file=sys.stderr,
        )
        return 2
    workdir = Path(args[1])
    if args[0] == "write":
        write(workdir)
        print(f"wrote {SNAPSHOT.relative_to(REPO)} from {workdir / 'store'}")
        return 0
    diff = differences(graph_dump(workdir / "store"), graph_dump(SNAPSHOT))
    for line in diff:
        print(line)
    print("snapshot:", "matches" if not diff else f"DIFFERS ({len(diff)} rows)")
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
