"""The committed store demo/store.rl: the README's queries, the mask, and its limits.

That a fresh replay leaves the same graph is checked in test_replay_e2e.py, on
the replay that test already runs; demo/snapshot.py says why that comparison is
also the check that the file holds no password, key or local path.
"""

from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path

import pytest

from demo.snapshot import (
    MASK,
    PLACEHOLDER,
    SNAPSHOT,
    VOLATILE,
    AmbiguousGraph,
    differences,
    graph_dump,
    placeholders,
    write,
)
from preflight.paths import RELATE_BIN, REPO, os_env

pytestmark = pytest.mark.relate

README = REPO / "README.md"
QUERY_BLOCK = re.compile(
    r"```sh\n(scripts/relate query --database demo/store\.rl [^\n]+)\n```\s*```jsonl\n(.*?)```",
    re.DOTALL,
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


def test_readme_queries_match_the_snapshot():
    blocks = QUERY_BLOCK.findall(README.read_text(encoding="utf-8"))
    assert len(blocks) == 5, "README lost a query block, or the block format changed"
    for command, expected in blocks:
        argv = shlex.split(command)
        out = subprocess.run(
            argv, cwd=REPO, capture_output=True, text=True, env=os_env(), check=False
        )
        assert out.returncode == 0, (command, out.stderr)
        assert out.stdout.splitlines() == expected.strip().splitlines(), command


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
