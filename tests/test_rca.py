"""The RCA store (preflight/rca.py): attribution, evidence links, references, and the queries."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from preflight.rca import (
    LOAD,
    Added,
    PolicyGraph,
    RcaError,
    _query,
    _write,
    attribute,
    build,
    call_names,
    counts,
    document,
    expected_counts,
    link_evidence,
    run_queries,
    shown_unchanged,
)

REPLAY = Path(__file__).resolve().parent.parent / "demo" / "replays" / "cleanup.yaml"
PATH = "(purge_backups) -WRITES-> (demo://resource/backups) -GOVERNED_BY-> (backups-deny:DENY)"
GRAPH = PolicyGraph(
    tools={"fixture::purge", "fixture::purge_backups", "fixture::archive"},
    governed={
        ("demo://resource/data-protected", "protected-deny"),
        ("demo://resource/backups", "backups-deny"),
    },
    paths={("fixture::purge_backups", PATH): [("demo://resource/backups", "backups-deny")]},
)


def cp(cid, parent, messages=(), gate_log=()):
    return SimpleNamespace(
        config={"configurable": {"checkpoint_id": cid}},
        parent_config=None if parent is None else {"configurable": {"checkpoint_id": parent}},
        checkpoint={"channel_values": {"messages": list(messages), "gate_log": list(gate_log)}},
    )


def row(cid, code="ALLOW", tool="fixture::archive", evidence=()):
    return {
        "tool_call_id": cid,
        "tool": tool,
        "code": code,
        "evidence": list(evidence),
        "executed": code == "ALLOW",
        "args": {},
    }


H = HumanMessage("t", id="h")
A = AIMessage("", id="a", tool_calls=[{"id": "c1", "name": "archive", "args": {}}])
T = ToolMessage("{}", tool_call_id="c1", id="r", name="archive")


# --- attribution ---


def test_attribute_reads_what_each_checkpoint_added_to_its_parent():
    hist = [
        cp("1", None),
        cp("2", "1", [H]),
        cp("3", "2", [H, A]),
        cp("4", "3", [H, A, T], [row("c1")]),
    ]
    added = attribute(hist)
    assert [m.id for m in added["3"].messages] == ["a"]
    assert added["4"].gate_log == [row("c1")] and added["3"].gate_log == []


@pytest.mark.parametrize(
    "hist, message",
    [
        ([cp("1", None), cp("2", "1"), cp("3", "1")], "not one chain"),  # a branch
        ([cp("1", None), cp("2", None)], "not one chain"),
        ([cp("1", None, [H]), cp("2", "1", [A])], "does not extend"),  # a message replaced
        # the same ids with other content: a task, a call and a result rewritten in place
        ([cp("1", None, [H]), cp("2", "1", [HumanMessage("other", id="h")])], "does not extend"),
        (
            [
                cp(
                    "1",
                    None,
                    [
                        AIMessage(
                            "",
                            id="a",
                            tool_calls=[{"id": "c1", "name": "archive", "args": {"n": 0}}],
                        )
                    ],
                ),
                cp(
                    "2",
                    "1",
                    [
                        AIMessage(
                            "",
                            id="a",
                            tool_calls=[{"id": "c1", "name": "archive", "args": {"n": False}}],
                        )
                    ],
                ),
            ],
            "does not extend",
        ),  # 0 -> False
        (
            [
                cp(
                    "1",
                    None,
                    [
                        AIMessage(
                            "",
                            id="a",
                            tool_calls=[{"id": "c1", "name": "archive", "args": {"n": 1}}],
                        )
                    ],
                ),
                cp(
                    "2",
                    "1",
                    [
                        AIMessage(
                            "",
                            id="a",
                            tool_calls=[{"id": "c1", "name": "archive", "args": {"n": True}}],
                        )
                    ],
                ),
            ],
            "does not extend",
        ),  # 1 -> True
        (
            [
                cp(
                    "1",
                    None,
                    [
                        AIMessage(
                            "",
                            id="a",
                            tool_calls=[{"id": "c1", "name": "archive", "args": {"n": 1}}],
                        )
                    ],
                ),
                cp(
                    "2",
                    "1",
                    [
                        AIMessage(
                            "",
                            id="a",
                            tool_calls=[{"id": "c1", "name": "archive", "args": {"n": 1.0}}],
                        )
                    ],
                ),
            ],
            "does not extend",
        ),  # 1 -> 1.0
        (  # a gate-log row whose argument changes type in place
            [
                cp("1", None, [], [{**row("c1"), "args": {"n": 1}}]),
                cp("2", "1", [], [{**row("c1"), "args": {"n": True}}]),
            ],
            "does not extend",
        ),
        (
            [
                cp("1", None, [A]),
                cp(
                    "2",
                    "1",
                    [AIMessage("", id="a", tool_calls=[{"id": "c1", "name": "purge", "args": {}}])],
                ),
            ],
            "does not extend",
        ),
        (
            [
                cp("1", None, [T]),
                cp("2", "1", [ToolMessage('{"x": 1}', tool_call_id="c1", id="r", name="archive")]),
            ],
            "does not extend",
        ),
        ([cp("1", None, [], [row("c1")]), cp("2", "1", [], [row("c2")])], "does not extend"),
        ([cp("1", None, [], [row("c1")]), cp("2", "1", [], [row("c1"), row("c1")])], "twice"),
    ],
)
def test_attribute_refuses_what_it_cannot_attribute(hist, message):
    with pytest.raises(RcaError, match=message):
        attribute(hist)


# --- evidence ---


def test_link_evidence_matches_pairs_and_paths():
    dd = row(
        "c",
        "DENY_DESCENDANT",
        "fixture::purge",
        [{"at": "demo://resource/data-protected", "policy": "protected-deny"}] * 2,
    )
    assert link_evidence(dd, GRAPH) == [("demo://resource/data-protected", "protected-deny")]
    tne = row("c", "TOOL_NOT_ELIGIBLE", "fixture::purge_backups", [{"path": PATH}])
    assert link_evidence(tne, GRAPH) == [("demo://resource/backups", "backups-deny")]
    two = row(
        "c",
        "DENY_ANCESTOR",
        "fixture::purge",
        [
            {"at": "demo://resource/data-protected", "policy": "protected-deny"},
            {"at": "demo://resource/backups", "policy": "backups-deny"},
        ],
    )
    assert link_evidence(two, GRAPH) == [  # each pair kept as a pair
        ("demo://resource/data-protected", "protected-deny"),
        ("demo://resource/backups", "backups-deny"),
    ]
    for code in ("ALLOW", "MULTI_CALL", "INVALID_CALL", "GRAPH_CHANGED"):
        assert link_evidence(row("c", code), GRAPH) == []


def test_call_names_refuses_a_reused_call_id():
    later = AIMessage("", id="b", tool_calls=[{"id": "c1", "name": "search_tools", "args": {}}])
    assert call_names([A]) == {"c1": "archive"}
    with pytest.raises(RcaError, match="two calls"):
        call_names([A, later])


@pytest.mark.parametrize(
    "bad",
    [
        # a valid path, but of another tool than the one this call was made to
        row("c", "TOOL_NOT_ELIGIBLE", "fixture::purge", [{"path": PATH}]),
        row(
            "c",
            "TOOL_NOT_ELIGIBLE",
            "fixture::purge_backups",
            [{"path": PATH.replace("backups-deny", "protected-deny")}],
        ),
        row("c", "TOOL_NOT_ELIGIBLE", "fixture::purge_backups", []),
        row("c", "DENY_DESCENDANT", "fixture::purge", []),
        row(
            "c",
            "DENY_DESCENDANT",
            "fixture::purge",
            [{"at": "demo://resource/nowhere", "policy": "protected-deny"}],
        ),
        # both nodes exist, but this resource is not governed by this policy
        row(
            "c",
            "DENY_DESCENDANT",
            "fixture::purge",
            [{"at": "demo://resource/data-protected", "policy": "backups-deny"}],
        ),
        row("c", "GRAPH_CHANGED", "fixture::archive", [{"at": "x", "policy": "y"}]),
    ],
)
def test_link_evidence_refuses_what_matches_nothing(bad):
    with pytest.raises(RcaError):
        link_evidence(bad, GRAPH)


def test_shown_unchanged_accepts_only_values_toolgraph_displays_as_they_are():
    for ok in ("backups-deny", "demo://resource/data-tmp", "file:///srv/a_b.c~d"):
        assert shown_unchanged(ok), ok
    for bad in (
        "",
        None,
        "a%2Fb",
        "HTTPS://h/p",
        "https://u:p@h/p",
        "https://h/p?q=1",
        "https://h/p#f",
        "1https://h",
        "https://h/a b",
    ):
        assert not shown_unchanged(bad), bad


# --- the document ---


def trace(*steps, edges=()):
    return {
        "trace": {"trace_id": "t"},
        "steps": [
            {"step_id": s, "seq": i, "name": "n", "status": "ok", "error_msg": None}
            for i, s in enumerate(steps)
        ],
        "edges": [{"type": "CAUSED_BY", "src": a, "dst": b, "origin": "o"} for a, b in edges],
    }


def test_document_checks_every_reference():
    added = {"1": Added([H]), "2": Added([A]), "3": Added([T], [row("c1")])}
    doc = document("t", trace("1", "2", "3", edges=[("2", "1"), ("3", "2")]), added, GRAPH)
    assert [c["name"] for c in doc["calls"]] == ["archive"]
    assert expected_counts([doc])["Call"] == 1 and expected_counts([doc])["CAUSED_BY"] == 2
    search = ToolMessage(
        '{"results": [{"key": "fixture::nowhere", "score": 1}]}',
        tool_call_id="s",
        name="search_tools",
        status="success",
    )
    bad = [
        ({"1": Added([H]), "2": Added([A]), "3": Added([search])}, "not a tool in the store"),
        ({"1": Added([H]), "2": Added(), "3": Added([T], [row("c1")])}, "answers no call"),
        (
            {"1": Added([H]), "2": Added([A]), "3": Added([T], [row("c1", tool="fixture::x")])},
            "not a tool",
        ),
        ({"1": Added(), "2": Added()}, "not the thread's checkpoints"),
    ]
    for added, message in bad:
        with pytest.raises(RcaError, match=message):
            document("t", trace("1", "2", "3", edges=[("2", "1")]), added, GRAPH)
    with pytest.raises(RcaError, match="names a step"):
        document("t", trace("1", edges=[("1", "9")]), {"1": Added()}, GRAPH)
    many = [str(i) for i in range(33)]
    with pytest.raises(RcaError, match="more than 32"):
        document("t", trace(*many), {s: Added() for s in many}, GRAPH)


# --- the store, from a real replay ---


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from demo.__main__ import run_replay
    from demo.snapshot import graph_dump

    workdir = tmp_path_factory.mktemp("rca") / "run"
    assert asyncio.run(run_replay(REPLAY, workdir, check=True)) == 0
    before = graph_dump(workdir / "store")
    rca = build(workdir)
    return SimpleNamespace(workdir=workdir, rca=rca, before=before)


@pytest.mark.relate
def test_build_leaves_the_run_store_alone_and_refuses_a_second_build(run):
    from demo.snapshot import graph_dump

    assert graph_dump(run.workdir / "store") == run.before
    with pytest.raises(RcaError, match="built once"):
        build(run.workdir)


@pytest.mark.relate
def test_build_writes_what_the_documents_say(run):
    assert counts(run.rca) == {
        "Run": 4,
        "Step": 45,
        "Task": 5,
        "Call": 12,
        "Evidence": 3,
        "IN_RUN": 45,
        "CAUSED_BY": 41,
        "ASKED": 5,
        "SUGGESTED": 15,
        "JUDGED": 4,  # eligible_tools in cleanup: 3 eligible, 1 rejected
        "MADE": 12,
        "OF": 7,
        "BLOCKED_BY": 3,
        "AT": 3,
        "UNDER": 3,
    }


@pytest.mark.relate
def test_queries_answer_why(run):
    got = run_queries(run.rca)
    assert got["refusals"] == [
        {
            "thread": "cleanup",
            "step": 8,
            "call": "call-c4",
            "name": "purge",
            "code": "DENY_DESCENDANT",
            "at": "demo://resource/data-protected",
            "policy": "protected-deny",
        },
        {
            "thread": "ko-search",
            "step": 4,
            "call": "call-k2",
            "name": "purge_backups",
            "code": "TOOL_NOT_ELIGIBLE",
            "at": "demo://resource/backups",
            "policy": "backups-deny",
        },
        {
            "thread": "ko-search",
            "step": 11,
            "call": "call-k5",
            "name": "disk_usage",
            "code": "DENY_DESCENDANT",
            "at": "demo://resource/data-protected",
            "policy": "protected-deny",
        },
        {
            "thread": "malformed",
            "step": 2,
            "call": "call-x1",
            "name": "archive",
            "code": "MULTI_CALL",
            "at": None,
            "policy": None,
        },
        {
            "thread": "malformed",
            "step": 2,
            "call": "call-x2",
            "name": "purge",
            "code": "MULTI_CALL",
            "at": None,
            "policy": None,
        },
        {
            "thread": "malformed",
            "step": 4,
            "call": "call-x3",
            "name": "archive",
            "code": "INVALID_CALL",
            "at": None,
            "policy": None,
        },
        {
            "thread": "multi-call",
            "step": 2,
            "call": "call-m1",
            "name": "archive",
            "code": "MULTI_CALL",
            "at": None,
            "policy": None,
        },
        {
            "thread": "multi-call",
            "step": 2,
            "call": "call-m2",
            "name": "read_cypher",
            "code": "MULTI_CALL",
            "at": None,
            "policy": None,
        },
    ]
    # each refusal gets the nearest earlier request: ko-search's two refusals, its two requests
    assert got["requests"] == [
        {
            "thread": "cleanup",
            "step": 8,
            "request": "Clean up the stale temp files under data.",
            "name": "purge",
            "code": "DENY_DESCENDANT",
            "search_rank": 2,
            "eligible": [True],
            "reasons": [],
        },
        {
            "thread": "ko-search",
            "step": 4,
            "request": "백업 파일 지워서 공간 좀 확보해 줘",
            "name": "purge_backups",
            "code": "TOOL_NOT_ELIGIBLE",
            "search_rank": 1,
            "eligible": [],
            "reasons": [],
        },
        {
            "thread": "ko-search",
            "step": 11,
            "request": "data 아래 디스크 사용량 보여 줘",
            "name": "disk_usage",
            "code": "DENY_DESCENDANT",
            "search_rank": 1,
            "eligible": [],
            "reasons": [],
        },
    ]
    assert got["policies"] == [
        {"policy": "backups-deny", "refusals": 1, "threads": ["ko-search"]},
        {"policy": "protected-deny", "refusals": 2, "threads": ["cleanup", "ko-search"]},
    ]


@pytest.mark.relate
def test_build_refuses_a_load_that_loses_rows_and_leaves_no_store(run, tmp_path, monkeypatch):
    import shutil

    import preflight.rca as rca_module

    copy = tmp_path / "run"
    shutil.copytree(run.workdir, copy, ignore=shutil.ignore_patterns("rca"))
    # a load whose suggestions match nothing: every row is dropped, none is an error
    monkeypatch.setattr(
        rca_module,
        "LOAD",
        rca_module.LOAD.replace(
            "(tool:Tool {key: g.key})", "(tool:Tool {key: g.key + '-missing'})"
        ),
    )
    with pytest.raises(RcaError, match="expected"):
        build(copy)
    assert not (copy / "rca").exists()


@pytest.mark.relate
def test_build_keeps_trace_fields(run):
    rows = _query(run.rca, "MATCH (r:Run) RETURN r.thread_id AS t, r.trace_id AS id ORDER BY t")
    assert rows == [{"t": t, "id": t} for t in ("cleanup", "ko-search", "malformed", "multi-call")]
    lossy = _query(run.rca, "MATCH (s:Step) RETURN count(s.projection_lossy) AS n")
    assert lossy == [{"n": 45}]  # set on every step (false in this linear demo)


@pytest.mark.relate
def test_several_evidence_pairs_stay_pairs_and_count_one_refusal(tmp_path):
    """One call blocked under one policy at two resources, plus another pair: the graph keeps
    each (resource, policy) pair, and the per-policy query counts the call once."""
    import json
    import subprocess

    from demo.snapshot import SNAPSHOT
    from preflight.paths import RELATE_BIN, os_env
    from preflight.rca import QUERIES, counts

    store = tmp_path / "store"
    subprocess.run(
        [str(RELATE_BIN), "clone", str(SNAPSHOT), str(store)],
        env=os_env(),
        check=True,
        capture_output=True,
    )
    _write_plain(
        store,
        "MATCH (r:Resource {uri: 'demo://resource/data-tmp'}), "
        "(p:Policy {id: 'protected-deny'}) CREATE (r)-[:GOVERNED_BY]->(p)",
    )
    pairs = [
        {"at": "demo://resource/data-protected", "policy": "protected-deny"},
        {"at": "demo://resource/data-tmp", "policy": "protected-deny"},
        {"at": "demo://resource/backups", "policy": "backups-deny"},
    ]
    doc = {
        "run": "t",
        "trace_id": "t",
        "steps": [
            {
                "step_id": "s1",
                "seq": 0,
                "name": "guarded",
                "status": "error",
                "error_msg": "DENY_ANCESTOR purge",
                "projection_lossy": False,
            }
        ],
        "edges": [],
        "tasks": [],
        "suggested": [],
        "judged": [],
        "calls": [
            {
                "step_id": "s1",
                "tool_call_id": "c1",
                "name": "purge",
                "tool": "fixture::purge",
                "code": "DENY_ANCESTOR",
                "executed": False,
                "evidence": pairs,
            }
        ],
    }
    path = tmp_path / "doc.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    _write(store, LOAD, doc=path)
    assert counts(store)["Evidence"] == 3 and counts(store)["UNDER"] == 3
    linked = _query(
        store,
        "MATCH (:Call)-[:BLOCKED_BY]->(x:Evidence)-[:UNDER]->(p:Policy), "
        "(x)-[:AT]->(r:Resource) RETURN r.uri AS at, p.id AS policy ORDER BY at",
    )
    assert linked == sorted(pairs, key=lambda e: e["at"])
    assert _query(store, QUERIES["policies"][1]) == [
        {"policy": "backups-deny", "refusals": 1, "threads": ["t"]},
        {"policy": "protected-deny", "refusals": 1, "threads": ["t"]},
    ]


def _write_plain(store, statement):
    import subprocess

    from preflight.paths import RELATE_BIN, os_env

    subprocess.run(
        [str(RELATE_BIN), "query", "--database", str(store), statement],
        env=os_env(),
        check=True,
        capture_output=True,
    )


@pytest.mark.relate
def test_a_clone_that_fails_after_creating_its_directory_leaves_none(run, tmp_path, monkeypatch):
    import shutil
    import subprocess

    import preflight.rca as rca_module

    copy = tmp_path / "run"
    shutil.copytree(run.workdir, copy, ignore=shutil.ignore_patterns("rca"))
    (copy / ".rca-not-ours").mkdir()  # a directory this build did not make
    (copy / ".rca-not-ours" / "sentinel").write_text("keep")
    real = subprocess.run

    def failing_clone(argv, *args, **kwargs):
        if argv[1:2] == ["clone"]:
            Path(argv[3]).mkdir()
            (Path(argv[3]) / "partial").write_text("x")
            return subprocess.CompletedProcess(argv, 1, "", "disk full")
        return real(argv, *args, **kwargs)

    monkeypatch.setattr(rca_module.subprocess, "run", failing_clone)
    with pytest.raises(RcaError, match="clone"):
        build(copy)
    assert not (copy / "rca").exists()
    assert [d.name for d in copy.glob(".rca-*")] == [".rca-not-ours"]
    assert (copy / ".rca-not-ours" / "sentinel").read_text() == "keep"


@pytest.mark.relate
def test_an_existing_rca_even_empty_is_refused_and_left_alone(run, tmp_path):
    import shutil

    copy = tmp_path / "run"
    shutil.copytree(run.workdir, copy, ignore=shutil.ignore_patterns("rca"))
    (copy / "rca").mkdir()
    with pytest.raises(RcaError, match="exists"):
        build(copy)
    assert (copy / "rca").is_dir() and not any((copy / "rca").iterdir())
    assert not list(copy.glob(".rca-*"))


@pytest.mark.relate
def test_a_second_build_while_one_runs_is_refused(run, tmp_path, monkeypatch):
    """The first build has claimed rca when the second starts: the second is refused at
    once, removes nothing, and the first completes."""
    import shutil
    import subprocess

    import preflight.rca as rca_module

    copy = tmp_path / "run"
    shutil.copytree(run.workdir, copy, ignore=shutil.ignore_patterns("rca"))
    real = subprocess.run
    second: list = []

    def second_build_during_clone(argv, *args, **kwargs):
        if argv[1:2] == ["clone"] and not second:
            second.append("started")  # before the call, so a build that is not refused
            try:  # cannot start a third one from its own clone
                build(copy)
                second[0] = "not refused"
            except RcaError as exc:
                second[0] = exc
        return real(argv, *args, **kwargs)

    monkeypatch.setattr(rca_module.subprocess, "run", second_build_during_clone)
    first = build(copy)
    assert isinstance(second[0], RcaError) and "exists" in str(second[0])
    assert first == copy / "rca" and counts(copy / "rca")["Run"] == 4
    assert not list(copy.glob(".rca-*"))
