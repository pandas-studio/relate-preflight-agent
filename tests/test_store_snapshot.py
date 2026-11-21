"""The committed store demo/store.rl: the README's queries, the mask, and its limits.

The README's blocks are run as argument lists, never through a shell, and only
in the two shapes of ``_blocks``: the committed file, read-only, and one
statement, with nothing fetched but the committed vectors. A block's output is
compared with the README, and the two newest blocks also with rows built here
from the fixtures, so that a statement and its printed output cannot drift
together.

That a fresh replay leaves the same graph is checked in test_replay_e2e.py, on
the replay that test already runs; demo/snapshot.py says why that comparison is
also the check that the file holds no password, key or local path.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

from demo.snapshot import (
    MASK,
    PLACEHOLDER,
    QUERY_VECTORS,
    SNAPSHOT,
    VOLATILE,
    AmbiguousGraph,
    differences,
    graph_dump,
    placeholders,
    query_vectors_text,
    write,
    write_query_vectors,
)
from preflight.embeddings import FIXTURE_FILE, FixtureProvider
from preflight.paths import RELATE_BIN, REPO, os_env
from preflight.pipeline import GOVERNANCE_FILE
from preflight.resources import load_table, uri

pytestmark = pytest.mark.relate

README = REPO / "README.md"
REPLAY = REPO / "demo" / "replays" / "cleanup.yaml"
# The one assignment a block may start with is its own group and is set in the
# child's environment; any other prefix leaves the block unmatched and the count short.
QUERY_BLOCK = re.compile(
    r"```sh\n(RELATE_PREVIEW=hybrid-search )?"
    r"(scripts/relate query --database demo/store\.rl [^\n]+)\n```\s*```jsonl\n(.*?)```",
    re.DOTALL,
)
HYBRID, COUNTERFACTUAL = "deny_on_resource", "deny_at_or_above"  # a column only that block has
_OPEN = ["scripts/relate", "query", "--database", "demo/store.rl", "--read-only", "--jsonl"]
_VECTORS = ["--fetch-params", "v=demo/query-vectors.json"]


def _relate(*args: str) -> subprocess.CompletedProcess:
    out = subprocess.run(
        [str(RELATE_BIN), *args], capture_output=True, text=True, env=os_env(), check=False
    )
    assert out.returncode == 0, out.stderr
    return out


def test_snapshot_holds_placeholders_not_run_values():
    """The four values a run draws are the fixed constants in the committed file, one node each."""
    assert placeholders(SNAPSHOT) == {pair: [value] for pair, value in PLACEHOLDER.items()}


def test_write_sets_the_placeholders(tmp_path):
    """write() on a store with run-drawn values: they are replaced, nothing else changes."""
    workdir = tmp_path / "run"
    _relate("clone", str(SNAPSHOT), str(workdir / "store"))
    _relate(
        "query",
        "--database",
        str(workdir / "store"),
        "MATCH (g:GraphMeta), (m:MCPServer), (s:SearchIndexState) SET "
        "g.instance_id = 'dfedbc4c-a948-46b6-9a38-59713dc94dbf', "
        "g.updated_at = '2026-11-20T04:04:23.861353Z', "
        "m.last_crawled_at = '2026-11-20T04:04:23.447493Z', "
        "s.publish_id = '4b888c99ceb2930c53ac1470272c5581'",
    )
    dest = tmp_path / "out.rl"
    write(workdir, dest)
    assert placeholders(dest) == {pair: [value] for pair, value in PLACEHOLDER.items()}
    assert differences(graph_dump(dest), graph_dump(workdir / "store")) == []


def test_dump_refuses_indistinguishable_nodes(tmp_path):
    copy = _writable_copy(tmp_path)
    _set(copy, "CREATE (:Twin {v: 1}), (:Twin {v: 1})")
    with pytest.raises(AmbiguousGraph):
        graph_dump(copy)


def _blocks() -> list[tuple[dict[str, str], list[str], str]]:
    """Every README query on the committed store: (extra environment, argv, printed rows).

    The arguments before the statement are exactly ``_OPEN``, and for the block that turns
    the preview feature on, ``_VECTORS`` too: no other option, file or URL reaches the CLI.
    """
    out = []
    for preview, command, expected in QUERY_BLOCK.findall(README.read_text(encoding="utf-8")):
        argv = shlex.split(command)
        assert argv[:-1] == _OPEN + (_VECTORS if preview else []), command
        out.append(({"RELATE_PREVIEW": "hybrid-search"} if preview else {}, argv, expected))
    return out


def _block(column: str) -> tuple[dict[str, str], list[str]]:
    """The one block whose statement returns ``column``."""
    found = [b for b in _blocks() if re.search(rf"\bAS\s+{column}\b", b[1][-1])]
    assert len(found) == 1, f"{len(found)} README blocks return a column {column}, expected 1"
    env, argv, _ = found[0]
    return env, argv


def _run(env: dict[str, str], argv: list[str]) -> list[str]:
    out = subprocess.run(
        argv, cwd=REPO, capture_output=True, text=True, env={**os_env(), **env}, check=False
    )
    assert out.returncode == 0, (argv, out.stderr)
    return out.stdout.splitlines()


def _rows(env: dict[str, str], argv: list[str]) -> list[dict]:
    return [json.loads(line) for line in _run(env, argv)]


def _k1() -> tuple[dict, dict]:
    """The replay's Korean search: the arguments of call-k1 and the answer the script expects."""
    [thread] = [
        t
        for t in yaml.safe_load(REPLAY.read_text(encoding="utf-8"))["threads"]
        if t["id"] == "ko-search"
    ]
    calls = [c for s in thread["steps"] for c in s.get("ai", {}).get("tool_calls", [])]
    answers = [e for s in thread["steps"] for e in s.get("expect", [])]
    [args] = [c["args"] for c in calls if c["id"] == "call-k1"]
    [answer] = [e["content"] for e in answers if e["tool_call_id"] == "call-k1"]
    return args, answer


def _governance() -> tuple[dict, set[str]]:
    """The authored governance, and the ids of its DENY policies."""
    gov = yaml.safe_load(GOVERNANCE_FILE.read_text(encoding="utf-8"))
    return gov, {p["id"] for p in gov["policies"] if p["effect"] == "DENY"}


def test_readme_queries_match_the_snapshot():
    blocks = _blocks()
    assert len(blocks) == 7, "README lost a query block, or the block format changed"
    for env, argv, expected in blocks:
        assert _run(env, argv) == expected.strip().splitlines(), argv


def test_query_vectors_are_the_fixture_embeddings_of_the_replays_search(tmp_path):
    again = "run .venv/bin/python -I -m demo.snapshot vectors"
    assert QUERY_VECTORS.read_bytes() == query_vectors_text().encode("utf-8"), again
    write_query_vectors(tmp_path / "vectors.json")
    assert (tmp_path / "vectors.json").read_bytes() == QUERY_VECTORS.read_bytes()
    # Not through the function that wrote the file: each text's own vector in the
    # fixture. The four sources weigh the same, so a file with the two vectors
    # swapped ranks the tools exactly alike and no query output would show it.
    args, _ = _k1()
    doc = json.loads(QUERY_VECTORS.read_text(encoding="utf-8"))
    provider = FixtureProvider(FIXTURE_FILE)
    for name in ("query", "translation"):
        assert doc[name]["text"] == args[name]
        assert doc[name]["vector"] == provider.embed([args[name]])[0], name
    assert doc["query"]["vector"] != doc["translation"]["vector"]


def test_hybrid_query_is_the_replays_ranking_joined_to_the_declared_access():
    """Every column: rank and score as search_tools answered call-k1 in the replay, access
    and resource as governance.yaml declares them, and the DENY policies on that resource."""
    _, answer = _k1()
    gov, deny = _governance()
    expected = []
    for hit in answer["results"]:
        [access] = [a for a in gov["data_access"] if a["tool"] == hit["key"]]  # one row a tool
        on_it = [p for p in gov["governed_by"].get(access["resource"], []) if p in deny]
        expected.append(
            {
                "tool": hit["key"],
                "score": hit["score"],
                "access": access["mode"],
                "resource": access["resource"],
                "deny_on_resource": on_it,
            }
        )
    env, argv = _block(HYBRID)
    assert _rows(env, argv) == expected
    for words in (answer["tokens"], answer["translation_tokens"]):
        assert f'FULLTEXT INDEX sd_text FOR "{words.lower()}"' in argv[-1]


def test_counterfactual_query_is_the_items_purge_goes_through_and_their_deny():
    """The items are the ones the fixture server's purge takes for ``data`` (items_under),
    each with the DENY policies governance.yaml puts on it or on a scope above it."""
    table = load_table()
    gov, deny = _governance()
    expected = []
    for item in table.items_under("data"):
        chain, at = [], item
        while at is not None:
            chain.append(uri(at))
            at = table.get(at).parent
        found = sorted(p for r in chain for p in gov["governed_by"].get(r, []) if p in deny)
        expected.append({"item": uri(item), "deny_at_or_above": found})
    rows = _rows(*_block(COUNTERFACTUAL))
    assert [{**r, "deny_at_or_above": sorted(r["deny_at_or_above"])} for r in rows] == expected


def test_both_queries_on_a_copy_with_what_the_committed_store_lacks(tmp_path):
    """Both its policies are DENY, neither sits on an item, and every tool declares one
    access. On a copy with an ALLOW on ``root`` and on ``tmp-1``, a DENY on ``prot-1``
    itself, and a second access for ``purge``: an ALLOW is not listed, the DENY on the item
    is, and the ranking still has its five tools, since it is cut before the join."""
    copy = _writable_copy(tmp_path)
    _set(
        copy,
        "MATCH (root:Resource {uri: 'demo://resource/root'}), "
        "(tmp:Resource {uri: 'demo://resource/tmp-1'}), "
        "(prot:Resource {uri: 'demo://resource/prot-1'}) "
        "CREATE (root)-[:GOVERNED_BY]->(:Policy {id: 'root-allow', effect: 'ALLOW'}), "
        "(tmp)-[:GOVERNED_BY]->(:Policy {id: 'tmp-allow', effect: 'ALLOW'}), "
        "(prot)-[:GOVERNED_BY]->(:Policy {id: 'item-deny', effect: 'DENY'})",
    )
    _set(
        copy,
        "MATCH (t:Tool {key: 'fixture::purge'}), (s:Resource {uri: 'demo://resource/scratch'}) "
        "CREATE (t)-[:READS]->(s)",
    )

    def on_copy(column: str) -> list[dict]:
        env, argv = _block(column)
        argv[argv.index("demo/store.rl")] = str(copy)
        return _rows(env, argv)

    assert {r["item"]: sorted(r["deny_at_or_above"]) for r in on_copy(COUNTERFACTUAL)} == {
        uri("prot-1"): ["item-deny", "protected-deny"],
        uri("tmp-1"): [],
        uri("tmp-2"): [],
    }
    committed = _rows(*_block(HYBRID))
    [purge] = [r for r in committed if r["tool"] == "fixture::purge"]
    second = {**purge, "access": "READS", "resource": uri("scratch")}
    hybrid = on_copy(HYBRID)
    assert [r["tool"] for r in hybrid if r != second] == [r["tool"] for r in committed]
    assert sorted(hybrid, key=json.dumps) == sorted([*committed, second], key=json.dumps)


def _writable_copy(tmp_path: Path) -> Path:
    dest = tmp_path / "copy"
    _relate("clone", str(SNAPSHOT), str(dest))
    return dest


def _set(store: Path, statement: str) -> None:
    _relate("query", "--database", str(store), statement)


def test_dump_sees_a_changed_property(tmp_path):
    copy = _writable_copy(tmp_path)
    assert differences(graph_dump(copy), graph_dump(SNAPSHOT)) == []
    _set(copy, "MATCH (t:Tool {key: 'fixture::purge'}) SET t.description = 'changed'")
    new, old = graph_dump(copy), graph_dump(SNAPSHOT)
    assert differences(new, old)
    changed = sorted(set(new["nodes"]) - set(old["nodes"]))
    assert len(changed) == 1 and '"key": "fixture::purge"' in changed[0]
    assert '"description": "changed"' in changed[0]
    # every relationship row that carries the node as an endpoint changes with it
    rels = set(new["relationships"]) - set(old["relationships"])
    assert rels and all('"description": "changed"' in r for r in rels)


def test_dump_sees_a_changed_relationship_property(tmp_path):
    copy = _writable_copy(tmp_path)
    _set(
        copy,
        "MATCH (:Agent)-[g:CAN_CALL]->(:Tool {key: 'fixture::purge'}) SET g.confidence = 'low'",
    )
    diff = differences(graph_dump(copy), graph_dump(SNAPSHOT))
    assert diff and all(d.startswith("relationships") for d in diff), diff


def test_dump_sees_a_removed_edge(tmp_path):
    copy = _writable_copy(tmp_path)
    _set(
        copy,
        "MATCH (:Resource {uri: 'demo://resource/data'})-[c:CONTAINS]->"
        "(:Resource {uri: 'demo://resource/data-protected'}) DELETE c",
    )
    diff = differences(graph_dump(copy), graph_dump(SNAPSHOT))
    assert diff == [d for d in diff if d.startswith("relationships only in the second")]
    assert len(diff) == 1 and "data-protected" in diff[0], diff


def test_dump_masks_exactly_the_volatile_values(tmp_path):
    copy = _writable_copy(tmp_path)
    _set(
        copy,
        "MATCH (g:GraphMeta), (m:MCPServer), (s:SearchIndexState) "
        "SET g.instance_id = 'x', g.updated_at = 'x', m.last_crawled_at = 'x', s.publish_id = 'x'",
    )
    assert differences(graph_dump(copy), graph_dump(SNAPSHOT)) == []
    dump = graph_dump(SNAPSHOT)
    masked = sum(row.count(f'"{MASK}"') for row in dump["nodes"])
    assert masked == len(VOLATILE)
