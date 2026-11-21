"""The repo's replay end to end, and mutated copies of it that must fail (negative controls)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

import demo.__main__ as demo_main
import demo.tracing as demo_tracing
from demo.__main__ import run_replay
from demo.snapshot import SNAPSHOT, differences, graph_dump
from preflight.rca import QUERIES

pytestmark = pytest.mark.relate

REPLAY = Path(__file__).resolve().parent.parent / "demo" / "replays" / "cleanup.yaml"
README = REPLAY.parent.parent.parent / "README.md"


def test_replay_passes(tmp_path, monkeypatch, capsys):
    def no_tracing(*args, **kwargs):
        raise AssertionError("a replay opened Langfuse tracing")

    monkeypatch.setattr(demo_main, "open_tracing", no_tracing)
    monkeypatch.setattr(demo_tracing, "Tracing", no_tracing)
    assert asyncio.run(run_replay(REPLAY, tmp_path / "run", check=True, rca=True)) == 0
    assert (tmp_path / "run" / "rca").is_dir()
    lines = capsys.readouterr().out.splitlines()
    assert [ln for ln in lines if ln.startswith("RESULT:")] == ["RESULT: PASS"]
    # 38 is counted from the checks this file's run makes (four threads of eight, two on
    # the tokens, four on the RCA answers), not read back from the counter that prints it
    assert [ln for ln in lines if ln.startswith("checks:")] == [
        "checks: 38 ok (--verbose prints each)"
    ]
    assert not [ln for ln in lines if ln.startswith("[")]
    assert all(question in lines for question, _ in QUERIES.values())
    # what the run printed for each thread, from its own messages, gate log and files
    stories = _stories(lines)
    assert list(stories) == ["multi-call", "malformed", "ko-search", "cleanup"]
    assert [s[-1] for s in stories.values()] == [
        "files  unchanged",
        "files  unchanged",
        "files  unchanged",
        "files  tree/tmp-1 → archive/tmp-1 · tree/tmp-2 removed · 3 unchanged",
    ]
    assert [ln for ln in stories["ko-search"] if ln.startswith("user ")] == [
        "user   백업 파일 지워서 공간 좀 확보해 줘",
        "user   data 아래 디스크 사용량 보여 줘",
    ]
    # the README's first block is the end of the cleanup story, line for line: from the
    # turn that sends the refused purge(data) to the files line
    top = README.read_text(encoding="utf-8").split("\n## Use case\n")[0]
    shown = top.split("```text\n")[1].split("```\n")[0].splitlines()
    story = stories["cleanup"]
    assert shown == story[-12:]
    assert shown[1] == "         purge(scope_id=data)  REFUSED DENY_DESCENDANT"
    assert top.split("```sh\n")[1].split("```\n")[0].splitlines() == [
        "uv sync --frozen",
        "uv sync --frozen --project envs/toolgraph",
        "scripts/install-relate.sh",
        "scripts/replay --workdir demo-run",
    ]
    # The graph this run left is the committed one, but for the four run-drawn values
    # (README: Where the data lives). This run has its own password, approval key and
    # work directory, and in CI its own machine and user, so this is also the check
    # that the file holds none of those (demo/snapshot.py).
    assert differences(graph_dump(tmp_path / "run" / "store"), graph_dump(SNAPSHOT)) == []


def _stories(lines: list[str]) -> dict[str, list[str]]:
    """Each thread's lines of a replay's output: from its header to the next blank line."""
    stories: dict[str, list[str]] = {}
    current = None
    for line in lines:
        if line.startswith("── "):
            current = stories.setdefault(line.split(" ── ")[0].removeprefix("── "), [])
        elif not line:
            current = None
        if current is not None:
            current.append(line)
    return stories


# The cleanup thread's purge(data) refusal; disk_usage(data) in ko-search has
# the same body, so mutations of it are anchored on the call id.
C4 = (
    "tool_call_id: call-c4\n"
    "            name: purge\n"
    "            status: error\n"
    "            content:\n"
    "              allow: false\n"
    "              code: DENY_DESCENDANT\n"
    "              detail: scope_id=data contains resources under a DENY policy\n"
    "              evidence:\n"
    '                - {at: "demo://resource/data-protected", policy: protected-deny}'
)


def _c4(old: str, new: str) -> tuple[str, str]:
    assert C4.count(old) == 1
    return C4, C4.replace(old, new)


MUTATIONS = {
    # what the gate returns for purge(data)
    "code": _c4("code: DENY_DESCENDANT", "code: DENY_ANCESTOR"),
    # a field the gate fills that the model reads but no code depends on
    "detail": _c4("detail: scope_id=data contains", "detail: scope_id=data holds"),
    # a refusal's allow flag
    "allow": _c4("allow: false", "allow: true"),
    # search_tools: a candidate key, the rank of the Korean query's top candidate,
    # the kiwi tokens it reports, and a fused score
    "rows": (
        '- {key: "fixture::purge_backups", score: 0.04688263125763126}',
        '- {key: "fixture::purge_backupz", score: 0.04688263125763126}',
    ),
    "rank": (  # two whole rows swapped: same keys and scores, another order
        '- {key: "fixture::purge_backups", score: 0.048915917503966164}\n'
        '                - {key: "fixture::disk_usage", score: 0.04841188524590165}',
        '- {key: "fixture::disk_usage", score: 0.04841188524590165}\n'
        '                - {key: "fixture::purge_backups", score: 0.048915917503966164}',
    ),
    "tokens": ("tokens: 백업 파일 지우 공간 확보", "tokens: 백업 파일 지워서 공간 확보"),
    "score": ("score: 0.047891458495966696}", "score: 0.0478}"),
    # the translation search_tools echoes, and its kiwi tokens
    "translation": (
        "              translation: show the disk usage under data\n"
        "              translation_tokens:",
        "              translation: show disk usage under data\n              translation_tokens:",
    ),
    "translation_tokens": (
        "translation_tokens: delete backup files free up some space",
        "translation_tokens: delete the backup files free up some space",
    ),
    # the model's call without its translation: the two-source search answers instead
    "translation_arg": ("                translation: show the disk usage under data\n", ""),
    # the Korean thread's one executed call, and its result
    "ko_executed": (
        "    executed:\n"
        '      - {tool: "fixture::disk_usage", args: {scope_id: data-tmp}, code: ALLOW}\n',
        "    executed: []\n",
    ),
    "ko_result": ("result: {bytes: 32, files: 2", "result: {bytes: 32, files: 3"),
    # toolgraph's tool-level refusal
    "rejected": ("reason: DENY_VIOLATION", "reason: UNMAPPED"),
    # a schema property type, outside any label name
    "schema": ("destructive_hint: {type: Boolean}", "destructive_hint: {type: String}"),
    # JSON types: a refusal's allow as 0, a schema count as true (Codex R2)
    "allow_int": _c4("allow: false", "allow: 0"),
    "count_bool": ("count: 11", "count: true"),
    # the stored gate_log's evidence comes from the same body; a wrong evidence
    # policy fails the ToolMessage and the gate_log comparison alike
    "evidence": _c4("policy: protected-deny}", "policy: backups-deny}"),
    # a malformed call's refusal (Codex R4)
    # (the tool result's line; the rca section names the code again, in a flow row)
    "invalid_call": ("              code: INVALID_CALL\n", "              code: UNKNOWN_TOOL\n"),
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


# What the file says the RCA store answers. The run itself is the unchanged one, so
# only the RCA stage may fail, and its store is still published.
RCA_MUTATIONS = {
    # the policy that blocked purge_backups
    "policy": (
        '      at: "demo://resource/backups"\n      policy: backups-deny\n',
        '      at: "demo://resource/backups"\n      policy: protected-deny\n',
    ),
    # the rank search gave purge for the cleanup request
    "rank": ("search_rank: 2", "search_rank: 3"),
    # a refusal the file leaves out
    "row": (
        "    - {thread: multi-call, step: 2, call: call-m2, name: read_cypher, "
        "code: MULTI_CALL, at: null, policy: null}\n",
        "",
    ),
}


@pytest.mark.parametrize("name", [*sorted(RCA_MUTATIONS), "absent"])
def test_replay_with_other_rca_answers_fails_in_the_rca_stage_only(tmp_path, name, capsys):
    text = REPLAY.read_text(encoding="utf-8")
    if name == "absent":
        head, section, _ = text.partition("\nrca:\n")
        assert section
        text = head + "\n"
    else:
        old, new = RCA_MUTATIONS[name]
        assert text.count(old) == 1
        text = text.replace(old, new)
    mutated = tmp_path / "mutated.yaml"
    mutated.write_text(text, encoding="utf-8")
    assert asyncio.run(run_replay(mutated, tmp_path / "run", check=True, rca=True)) == 1
    lines = capsys.readouterr().out.splitlines()
    failed = [ln for ln in lines if ln.startswith("[FAIL]")]
    assert failed and all(ln.startswith("[FAIL] rca: ") for ln in failed), failed
    [result] = [ln for ln in lines if ln.startswith("RESULT:")]
    assert result.startswith("RESULT: FAIL (rca: "), result
    assert (tmp_path / "run" / "rca").is_dir()
