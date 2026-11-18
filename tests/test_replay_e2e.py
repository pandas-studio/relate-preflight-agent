"""The repo's replay end to end, and mutated copies of it that must fail (negative controls)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from demo.__main__ import run_replay

pytestmark = pytest.mark.relate

REPLAY = Path(__file__).resolve().parent.parent / "demo" / "replays" / "cleanup.yaml"


def test_replay_passes(tmp_path):
    assert asyncio.run(run_replay(REPLAY, tmp_path / "run", check=True)) == 0


MUTATIONS = {
    # what the gate returns for purge(data)
    "code": ("code: DENY_DESCENDANT", "code: DENY_ANCESTOR"),
    # a field the gate fills that the model reads but no code depends on
    "detail": ("detail: scope_id=data contains", "detail: scope_id=data holds"),
    # a refusal's allow flag
    "allow": (
        "allow: false\n              code: DENY_DESCENDANT",
        "allow: true\n              code: DENY_DESCENDANT",
    ),
    # the full-text candidates
    "rows": ('- {key: "fixture::purge_backups"}', '- {key: "fixture::purge_backupz"}'),
    # toolgraph's tool-level refusal
    "rejected": ("reason: DENY_VIOLATION", "reason: UNMAPPED"),
    # a schema property type, outside any label name
    "schema": ("destructive_hint: {type: Boolean}", "destructive_hint: {type: String}"),
    # JSON types: a refusal's allow as 0, a schema count as true (Codex R2)
    "allow_int": (
        "allow: false\n              code: DENY_DESCENDANT",
        "allow: 0\n              code: DENY_DESCENDANT",
    ),
    "count_bool": ("count: 11", "count: true"),
    # the stored gate_log's evidence comes from the same body; a wrong evidence
    # policy fails the ToolMessage and the gate_log comparison alike
    "evidence": ("policy: protected-deny}", "policy: backups-deny}"),
    # a malformed call's refusal (Codex R4)
    "invalid_call": ("code: INVALID_CALL", "code: UNKNOWN_TOOL"),
    # which calls really executed
    "executed": ('      - {tool: "fixture::archive", args: {item_id: tmp-1}, code: ALLOW}\n', ""),
    # the demo root afterwards: a file's content, a missing file, an extra file
    # (all anchored on the cleanup thread's manifest, the only one with archive/tmp-1)
    "file_content": ('archive/tmp-1: "demo file tmp-1\\n"', 'archive/tmp-1: "changed\\n"'),
    "file_missing": (
        'archive/tmp-1: "demo file tmp-1\\n"\n        tree/prot-1: "demo file prot-1\\n"\n',
        'archive/tmp-1: "demo file tmp-1\\n"\n',
    ),
    "file_extra": (
        'archive/tmp-1: "demo file tmp-1\\n"',
        'archive/tmp-1: "demo file tmp-1\\n"\n        tree/tmp-2: "demo file tmp-2\\n"',
    ),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_mutated_replay_fails(tmp_path, name, capsys):
    old, new = MUTATIONS[name]
    text = REPLAY.read_text(encoding="utf-8")
    assert text.count(old) == 1
    mutated = tmp_path / "mutated.yaml"
    mutated.write_text(text.replace(old, new), encoding="utf-8")
    assert asyncio.run(run_replay(mutated, tmp_path / "run", check=True)) == 1
    assert "[FAIL]" in capsys.readouterr().out
