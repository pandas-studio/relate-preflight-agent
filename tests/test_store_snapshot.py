"""The committed store demo/store.rl: the README's queries, the mask, and its limits.

The seven statements the README shows on the file are ``STATEMENTS`` here, and
the README's command lines must be those statements in the two fixed forms of
``_command``, character for character. Nothing read from the README is ever
run: the tests run their own statements and compare what the README prints.
The rows of the two newest blocks are also compared with rows built from the
fixtures, so that a statement and its printed output cannot drift together.

That a fresh replay leaves the same graph is checked in test_replay_e2e.py, on
the replay that test already runs; demo/snapshot.py says why that comparison is
also the check that the file's graph holds no password, key or local path.
"""

from __future__ import annotations

import json
import re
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
# What the README runs on the committed file, in the order it shows them.
STATEMENTS = {
    "edges": (
        "MATCH (a)-[r]->(b) RETURN labels(a)[0] AS src, type(r) AS rel, labels(b)[0] AS dst, "
        "count(*) AS n ORDER BY src, rel, dst"
    ),
    "declared": (
        "MATCH (:Agent {id: "
        "'cleanup-agent'})-[:CAN_CALL]->(t:Tool)-[e:READS|WRITES]->(r:Resource) OPTIONAL "
        "MATCH (r)-[:GOVERNED_BY]->(p:Policy) RETURN t.key AS tool, type(e) AS access, r.uri "
        "AS resource, p.id AS policy ORDER BY tool"
    ),
    "deny_below": (
        "UNWIND ['data', 'data-tmp'] AS id MATCH (s:Resource {uri: 'demo://resource/' + id}) "
        "OPTIONAL MATCH (s)-[:CONTAINS*0..16]->(d:Resource)-[:GOVERNED_BY]->(p:Policy) "
        "RETURN id AS scope, d.uri AS deny_below, p.id AS policy ORDER BY scope"
    ),
    "counterfactual": (
        "MATCH (:Resource {uri: 'demo://resource/data'})-[:CONTAINS*1..16]->(f:Resource) "
        "WHERE NOT (f)-[:CONTAINS]->(:Resource) OPTIONAL MATCH "
        "(f)<-[:CONTAINS*0..16]-(:Resource)-[:GOVERNED_BY]->(p:Policy {effect: 'DENY'}) "
        "RETURN f.uri AS item, collect(DISTINCT p.id) AS deny_at_or_above ORDER BY item"
    ),
    "tokens": ("MATCH (d:SearchDoc) RETURN d.key AS tool, d.tokens AS tokens ORDER BY tool"),
    "full_text": (
        "MATCH (d:SearchDoc) SEARCH d IN (FULLTEXT INDEX sd_text FOR '디스크 사용량' LIMIT 5) "
        "SCORE AS s RETURN d.key AS tool, s ORDER BY s DESC, tool"
    ),
    "hybrid": (
        "MATCH (d:SearchDoc) SEARCH d IN (COMBINE (VECTOR INDEX sd_vec FOR $v.query.vector "
        "LIMIT 5, VECTOR INDEX sd_vec FOR $v.translation.vector LIMIT 5, FULLTEXT INDEX "
        'sd_text FOR "백업 파일 지우 공간 확보" LIMIT 5, FULLTEXT INDEX sd_text FOR "delete backup '
        'files free up some space" LIMIT 5) USING WRRF LIMIT 5) SCORE AS score WITH d.key AS '
        "tool, score ORDER BY score DESC, tool LIMIT 5 OPTIONAL MATCH (:Tool {key: "
        "tool})-[e:READS|WRITES]->(r:Resource) OPTIONAL MATCH (r)-[:GOVERNED_BY]->(p:Policy "
        '{effect: "DENY"}) RETURN tool, score, type(e) AS access, r.uri AS resource, '
        "collect(p.id) AS deny_on_resource ORDER BY score DESC, tool"
    ),
}
HEAD = "scripts/relate query --database demo/store.rl --read-only --jsonl"
# The hybrid statement alone needs the preview feature and the two recorded embeddings.
PREVIEW = "RELATE_PREVIEW=hybrid-search"
VECTORS = "--fetch-params v=demo/query-vectors.json"
# Any command line on the file that the README follows with rows, whatever it starts with.
README_BLOCK = re.compile(
    r"```sh\n([^\n]*demo/store\.rl[^\n]*)\n```\s*```jsonl\n(.*?)```", re.DOTALL
)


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


def _command(name: str) -> str:
    """The line the README shows for a statement, as a shell reads it."""
    statement = STATEMENTS[name]
    if name != "hybrid":
        assert not set(statement) & set('"$`\\!'), f"{name}: not safe between double quotes"
        return f'{HEAD} "{statement}"'
    # $v must reach the CLI, so this one is between single quotes
    assert "'" not in statement, "hybrid: not safe between single quotes"
    return f"{PREVIEW} {HEAD} {VECTORS} '{statement}'"


def _run(name: str, database: Path | str = "demo/store.rl") -> list[str]:
    """One of STATEMENTS on a store, with the arguments its README line has."""
    argv = HEAD.split()
    argv[argv.index("demo/store.rl")] = str(database)
    env = os_env()
    if name == "hybrid":
        argv += VECTORS.split()
        env["RELATE_PREVIEW"] = PREVIEW.split("=")[1]
    out = subprocess.run(
        [*argv, STATEMENTS[name]],
        cwd=REPO,
        capture_output=True,
        text=True,
        env=env,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    assert out.returncode == 0, (name, out.stderr)
    return out.stdout.splitlines()


def _rows(name: str, database: Path | str = "demo/store.rl") -> list[dict]:
    return [json.loads(line) for line in _run(name, database)]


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
    """The README's command lines are STATEMENTS word for word, in order, and each prints
    the rows shown. The comparison is of text: no part of the README is run."""
    blocks = README_BLOCK.findall(README.read_text(encoding="utf-8"))
    assert [command for command, _ in blocks] == [_command(name) for name in STATEMENTS]
    for name, (_, shown) in zip(STATEMENTS, blocks, strict=True):
        assert _run(name) == shown.strip().splitlines(), name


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
    assert _rows("hybrid") == expected
    for words in (answer["tokens"], answer["translation_tokens"]):
        assert f'FULLTEXT INDEX sd_text FOR "{words.lower()}"' in STATEMENTS["hybrid"]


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
    rows = _rows("counterfactual")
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

    on_copy = {r["item"]: sorted(r["deny_at_or_above"]) for r in _rows("counterfactual", copy)}
    assert on_copy == {
        uri("prot-1"): ["item-deny", "protected-deny"],
        uri("tmp-1"): [],
        uri("tmp-2"): [],
    }
    committed = _rows("hybrid")
    [purge] = [r for r in committed if r["tool"] == "fixture::purge"]
    second = {**purge, "access": "READS", "resource": uri("scratch")}
    hybrid = _rows("hybrid", copy)
    # purge twice at its own rank, either access first, and every other tool where it was
    ranked = [r["tool"] for r in committed]
    at = ranked.index("fixture::purge")
    assert [r["tool"] for r in hybrid] == ranked[:at] + ["fixture::purge"] + ranked[at:]

    def canonical(rows: list[dict]) -> list[str]:
        return sorted(json.dumps(r, sort_keys=True) for r in rows)

    assert canonical(hybrid) == canonical([*committed, second])


def _writable_copy(tmp_path: Path) -> Path:
    dest = tmp_path / "copy"
    _relate("clone", str(SNAPSHOT), str(dest))
    return dest


def _set(store: Path, statement: str) -> None:
    _relate("query", "--database", str(store), statement)


def test_query_reads_a_row_with_a_unicode_line_separator_as_one_row():
    """Relate writes U+2028 and U+0085 inside a JSON string as they are."""
    from demo.snapshot import query

    rows = query(SNAPSHOT, r"UNWIND [1, 2] AS n RETURN n, 'first\u2028second\u0085third' AS text")
    assert rows == [
        {"n": 1, "text": "first\u2028second\u0085third"},
        {"n": 2, "text": "first\u2028second\u0085third"},
    ]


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
