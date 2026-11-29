"""The RCA store (preflight/rca.py): attribution, evidence links, references, and the queries."""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
import re
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import warnings
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from demo.replay import canon
from preflight.paths import os_env
from preflight.rca import (
    DEPTH,
    LOAD,
    QUERIES,
    TRACEGRAPH,
    Added,
    PolicyGraph,
    RcaError,
    _query,
    _write,
    attribute,
    build,
    counts,
    deny_paths,
    document,
    expected_counts,
    ingest,
    link_evidence,
    model_calls,
    rename_noreplace,
    run_queries,
    shown_unchanged,
    snapshot,
    threads,
)

REPLAY = Path(__file__).resolve().parent.parent / "demo" / "replays" / "cleanup.yaml"
PATH = "(purge_backups) -WRITES-> (demo://resource/backups) -GOVERNED_BY-> (backups-deny:DENY)"
GRAPH = PolicyGraph(
    tools={"fixture::purge", "fixture::purge_backups", "fixture::archive"},
    governed={
        ("demo://resource/data-protected", "protected-deny"),
        ("demo://resource/backups", "backups-deny"),
    },
    resources={"demo://resource/tmp-1"},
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
        "args": {"item_id": "tmp-1"},
    }


H = HumanMessage("t", id="h")
A = AIMessage(
    "", id="a", tool_calls=[{"id": "c1", "name": "archive", "args": {"item_id": "tmp-1"}}]
)
T = ToolMessage("{}", tool_call_id="c1", id="r", name="archive")
A2 = AIMessage("", id="a2", tool_calls=[{"id": "c1", "name": "archive", "args": {}}])
T2 = ToolMessage("{}", tool_call_id="c1", id="r2", name="archive")
MULTI = AIMessage(
    "",
    id="m",
    tool_calls=[
        {"id": "m1", "name": "archive", "args": {}},
        {"id": "m2", "name": "read_cypher", "args": {}},
    ],
)
M1 = ToolMessage("{}", tool_call_id="m1", id="rm1", name="archive")
M2 = ToolMessage("{}", tool_call_id="m2", id="rm2", name="read_cypher")
READ = AIMessage("", id="s", tool_calls=[{"id": "s1", "name": "search_tools", "args": {}}])
READ_T = ToolMessage('{"results": []}', tool_call_id="s1", id="rs", name="search_tools")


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
    # a read tool's result carries no row; a turn of two calls carries one row per call
    rows = [row("m1", "MULTI_CALL", None), row("m2", "MULTI_CALL", None)]
    hist = [
        cp("1", None, [H, READ]),
        cp("2", "1", [H, READ, READ_T]),
        cp("3", "2", [H, READ, READ_T, MULTI]),
        cp("4", "3", [H, READ, READ_T, MULTI, M1, M2], rows),
    ]
    added = attribute(hist)
    assert added["2"].gate_log == [] and added["4"].gate_log == rows
    # a thread that stops on a turn with calls: nothing answered them, nothing to record
    stopped = attribute([cp("1", None, [H]), cp("2", "1", [H, A])])
    assert [m.id for m in stopped["2"].messages] == ["a"] and stopped["2"].gate_log == []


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
                cp("1", None, [H, A]),
                cp("2", "1", [H, A, T], [{**row("c1"), "args": {"n": 1}}]),
                cp("3", "2", [H, A, T], [{**row("c1"), "args": {"n": True}}]),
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
                cp("1", None, [H, A]),
                cp("2", "1", [H, A, T], [row("c1")]),
                cp(
                    "3",
                    "2",
                    [H, A, ToolMessage('{"x": 1}', tool_call_id="c1", id="r", name="archive")],
                    [row("c1")],
                ),
            ],
            "does not extend",
        ),
        (
            [
                cp("1", None, [H, A]),
                cp("2", "1", [H, A, T], [row("c1")]),
                cp("3", "2", [H, A, T], [row("c2")]),
            ],
            "does not extend",
        ),
        (  # a later turn reuses a call id, so its row would be the second under that id
            [
                cp("1", None, [H, A]),
                cp("2", "1", [H, A, T], [row("c1")]),
                cp("3", "2", [H, A, T, A2], [row("c1")]),
                cp("4", "3", [H, A, T, A2, T2], [row("c1"), row("c1")]),
            ],
            "twice",
        ),
        # a guarded call answered with no gate-log row
        ([cp("1", None, [H, A]), cp("2", "1", [H, A, T])], "one to one"),
        # a turn of two calls, both answered, one row missing
        (
            [
                cp("1", None, [H, MULTI]),
                cp("2", "1", [H, MULTI, M1, M2], [row("m1", "MULTI_CALL")]),
            ],
            "one to one",
        ),
        # a row for a call that has no result on this step
        (
            [cp("1", None, [H, A]), cp("2", "1", [H, A, T], [row("c1"), row("c9")])],
            "one to one",
        ),
        # a guarded call the next step leaves unanswered: no result and no row
        ([cp("1", None, [H, A]), cp("2", "1", [H, A, AIMessage("", id="a3")])], "one to one"),
        # a row on a step that answers nothing, and a row for a read tool's call
        ([cp("1", None, [H, A]), cp("2", "1", [H, A], [row("c1")])], "one to one"),
        ([cp("1", None, [H, READ]), cp("2", "1", [H, READ, READ_T], [row("s1")])], "one to one"),
        # a result on a step whose parent does not end with the turn it answers
        ([cp("1", None, [H]), cp("2", "1", [H, T], [row("c1")])], "one to one"),
        # a message id used by two steps, and a message without one
        ([cp("1", None, [H]), cp("2", "1", [H, HumanMessage("t", id="h")])], "no id of its own"),
        ([cp("1", None, [HumanMessage("t")])], "no id of its own"),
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
    # refused for another reason than a policy (not granted, not listed): no path to link
    assert link_evidence(row("c", "TOOL_NOT_ELIGIBLE", "fixture::purge_backups"), GRAPH) == []
    # an empty list, not anything else that is false or empty
    for not_a_list in (False, "", {}, None, ["path"]):
        for code in ("TOOL_NOT_ELIGIBLE", "ALLOW", "DENY_ANCESTOR"):
            bad = {**row("c", code, "fixture::purge_backups"), "evidence": not_a_list}
            with pytest.raises(RcaError, match="c: its evidence is not a list of objects"):
                link_evidence(bad, GRAPH)


def test_call_names_refuses_a_reused_call_id():
    later = AIMessage("", id="b", tool_calls=[{"id": "c1", "name": "search_tools", "args": {}}])
    assert model_calls([A]) == {"c1": A.tool_calls[0]}
    with pytest.raises(RcaError, match="two calls"):
        model_calls([A, later])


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
        row("c", "DENY_DESCENDANT", "fixture::purge", []),
        row("c", "DENY_ANCESTOR", "fixture::purge", []),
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


def test_an_error_never_prints_a_value_toolgraph_would_not_display(monkeypatch):
    import preflight.rca as rca_module

    secret = "demo://user:synthetic-marker@host/a"
    found = {"key": "fixture::purge", "tool": "purge", "mode": "WRITES", "policy": "p-deny"}
    monkeypatch.setattr(
        rca_module, "_query", lambda store, statement, **p: [{**found, "at": secret}]
    )
    with pytest.raises(RcaError, match="a resource on a DENY path of tool 'fixture::purge'") as e:
        deny_paths(Path("unused"))
    assert "synthetic-marker" not in str(e.value)
    bad = row("c", "DENY_DESCENDANT", "fixture::purge", [{"at": secret, "policy": "p-deny"}])
    with pytest.raises(RcaError, match=r"c: \(<not shown>, 'p-deny'\) is not") as e:
        link_evidence(bad, GRAPH)
    assert "synthetic-marker" not in str(e.value)
    path = f"(purge) -WRITES-> ({secret}) -GOVERNED_BY-> (p-deny:DENY)"
    bad = row("c", "TOOL_NOT_ELIGIBLE", "fixture::purge", [{"path": path}])
    with pytest.raises(RcaError, match="c: its evidence path is not a DENY path") as e:
        link_evidence(bad, GRAPH)
    assert "synthetic-marker" not in str(e.value)


def test_threads_reads_a_database_whose_path_has_uri_characters(tmp_path):
    for name in ("run#1", "run?1", "run%201"):
        db = tmp_path / name / "checkpoints.sqlite"
        db.parent.mkdir()
        with sqlite3.connect(db) as conn:
            conn.execute("CREATE TABLE checkpoints (thread_id TEXT)")
            conn.executemany("INSERT INTO checkpoints VALUES (?)", [("b",), ("a",), ("a",)])
        conn.close()
        assert threads(db) == ["a", "b"], name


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
    named = document("thread-1", trace("1", "2", "3"), added, GRAPH)
    assert (named["run"], named["trace_id"]) == ("thread-1", "t")  # each from its own source
    lossy = trace("1", "2", "3")
    lossy["steps"][1]["projection_lossy"] = True
    lossy["steps"][2]["projection_lossy"] = False
    kept = document("t", lossy, added, GRAPH)["steps"]
    assert [s["projection_lossy"] for s in kept] == [None, True, False]
    assert expected_counts([doc])["Call"] == 1 and expected_counts([doc])["CAUSED_BY"] == 2
    # toolgraph rejecting a candidate it resolved to no tool is an answer, not a missing
    # reference: kept with its reason, linked to no tool
    asked = AIMessage("", id="e", tool_calls=[{"id": "e1", "name": "eligible_tools", "args": {}}])

    def judged(*rejected):
        return ToolMessage(
            json.dumps({"eligible": ["fixture::archive"], "rejected": list(rejected)}),
            tool_call_id="e1",
            id="et",
            name="eligible_tools",
            status="success",
        )

    unknown = {"candidate": "fixture::missing", "tool_key": None, "reason": "TOOL_NOT_FOUND"}
    denied = {"candidate": "purge", "tool_key": "fixture::purge", "reason": "DENY_VIOLATION"}
    answers = {"1": Added([H]), "2": Added([asked]), "3": Added([judged(unknown, denied)])}
    got = document("t", trace("1", "2", "3"), answers, GRAPH)
    assert got["unresolved"] == [
        {"step_id": "3", "candidate": "fixture::missing", "reason": "TOOL_NOT_FOUND"}
    ]
    assert [(j["key"], j["eligible"], j["reason"]) for j in got["judged"]] == [
        ("fixture::archive", True, None),
        ("fixture::purge", False, "DENY_VIOLATION"),
    ]
    counted = expected_counts([got])
    assert (counted["Unresolved"], counted["JUDGED_UNRESOLVED"], counted["JUDGED"]) == (1, 1, 2)
    for not_toolgraphs in (
        {},
        "fixture::archive",
        {"candidate": "fixture::archive", "reason": "NOT_GRANTED"},  # no tool_key at all
        {"candidate": "fixture::archive", "tool_key": None, "reason": "NOT_GRANTED"},
        {"candidate": None, "tool_key": None, "reason": "TOOL_NOT_FOUND"},
        {"candidate": "x", "tool_key": None, "reason": None},
    ):
        with pytest.raises(RcaError, match="e1 has a rejected row that is not toolgraph's"):
            bad = answers | {"3": Added([judged(not_toolgraphs)])}
            document("t", trace("1", "2", "3"), bad, GRAPH)
    ambiguous = {"candidate": "purge", "tool_key": None, "reason": "AMBIGUOUS_TOOL"}
    kept = document("t", trace("1", "2", "3"), answers | {"3": Added([judged(ambiguous)])}, GRAPH)
    assert [u["reason"] for u in kept["unresolved"]] == ["AMBIGUOUS_TOOL"]
    gone = {"candidate": "x", "tool_key": "fixture::gone", "reason": "DENY_VIOLATION"}
    with pytest.raises(RcaError, match="eligible_tools names 'fixture::gone'"):
        document("t", trace("1", "2", "3"), answers | {"3": Added([judged(gone)])}, GRAPH)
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
        (  # a row for another tool than the one the model called
            {"1": Added([H]), "2": Added([A]), "3": Added([T], [row("c1", tool="fixture::purge")])},
            "is for 'fixture::purge', but the model called 'archive'",
        ),
        (  # a row with no tool, under a code the guarded node always logs with one
            {"1": Added([H]), "2": Added([A]), "3": Added([T], [row("c1", "DENY_ANCESTOR", None)])},
            r"c1 \(DENY_ANCESTOR\) names no tool",
        ),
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
        "Step": 47,
        "Task": 5,
        "Call": 12,
        "Evidence": 3,
        "Unresolved": 0,
        "IN_RUN": 47,
        "CAUSED_BY": 43,
        "ASKED": 5,
        "SUGGESTED": 15,
        "JUDGED": 4,  # eligible_tools in cleanup: 3 eligible, 1 rejected
        "JUDGED_UNRESOLVED": 0,
        "MADE": 12,
        "OF": 7,
        "TARGETS": 6,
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


README = REPLAY.parent.parent.parent / "README.md"
README_QUERY = re.compile(
    r"```sh\n(scripts/relate query --database demo-run/rca [^\n]+)\n```\s*```jsonl\n(.*?)```",
    re.DOTALL,
)
README_TRACEGRAPH = re.compile(
    r"```sh\n(\.venv/bin/tracegraph ingest [^\n]+)\n(\.venv/bin/tracegraph analyze [^\n]+)\n```"
    r"\s*```text\n(.*?)```",
    re.DOTALL,
)


@pytest.mark.relate
def test_readme_rca_queries_are_this_modules_and_answer_as_shown(run):
    """Each README block is one of QUERIES, word for word, run as written on a fresh
    replay's RCA store (only the store's path differs), and prints the rows shown."""
    blocks = README_QUERY.findall(README.read_text(encoding="utf-8"))
    head = (
        "scripts/relate query --database demo-run/rca --read-only --jsonl "
        f"--max-traversal-depth {DEPTH}"
    )
    # the command's text, not its parsed arguments: a shell must read it the same way
    assert [command for command, _ in blocks] == [
        f'{head} "{statement}"' for _, statement in QUERIES.values()
    ]
    for _, statement in QUERIES.values():
        assert not set(statement) & set('"$`\\!'), "not safe between double quotes"
    for command, shown_rows in blocks:
        argv = shlex.split(command)
        assert argv[3] == "demo-run/rca"
        argv[3] = str(run.rca)
        out = subprocess.run(
            argv, cwd=README.parent, capture_output=True, text=True, env=os_env(), check=False
        )
        assert out.returncode == 0, (command, out.stderr)
        assert out.stdout.splitlines() == shown_rows.strip().splitlines(), command


@pytest.mark.relate
def test_a_row_with_a_unicode_line_separator_in_a_string_is_one_row():
    """Relate writes U+2028 and U+0085 inside a JSON string as they are; a row ends at a
    line feed and nowhere else."""
    from demo.snapshot import SNAPSHOT

    text = "first\u2028second\u0085third"
    assert _query(SNAPSHOT, "UNWIND [1, 2] AS n RETURN n, $text AS text", text=text) == [
        {"n": 1, "text": text},
        {"n": 2, "text": text},
    ]


@pytest.mark.relate
def test_the_command_a_replay_prints_for_its_rca_store_answers(run):
    from demo.__main__ import RCA_INSPECT

    assert _query(run.rca, RCA_INSPECT) == [
        {"policy": "backups-deny", "refusals": 1},
        {"policy": "protected-deny", "refusals": 2},
    ]


@pytest.mark.relate
def test_readme_tracegraph_commands_print_what_is_shown(run, tmp_path):
    """The README's two tracegraph commands, on a copy of a fresh replay's checkpoints:
    the lines shown are the first lines printed, and the failed step is the refusal's."""
    [(ingest_cmd, analyze_cmd, shown_lines)] = README_TRACEGRAPH.findall(
        README.read_text(encoding="utf-8")
    )
    snapshot(run.workdir / "checkpoints.sqlite", tmp_path / "checkpoints.sqlite")
    out = None
    for command in (ingest_cmd, analyze_cmd):
        argv = shlex.split(command)
        assert argv[0] == ".venv/bin/tracegraph"
        assert all(a.startswith("demo-run/") for a in argv if "demo-run" in a)
        argv = [str(TRACEGRAPH), *(a.replace("demo-run", str(tmp_path), 1) for a in argv[1:])]
        out = subprocess.run(argv, capture_output=True, text=True, env=os_env(), check=False)
        assert out.returncode == 0, (command, out.stderr)
    shown_lines = shown_lines.strip("\n").splitlines()
    assert out.stdout.splitlines()[: len(shown_lines)] == shown_lines
    assert shown_lines[-1].endswith("guarded (CHAIN, step 8)")
    [refusal] = [r for r in run_queries(run.rca)["refusals"] if r["thread"] == "cleanup"]
    assert refusal["step"] == 8


# --- one refusal as a picture (demo/diagram.py), on the same replay ---

PICTURE_COMMAND = ".venv/bin/python -I -m demo.diagram demo-run/rca cleanup call-c4"
README_PICTURE = re.compile(
    r"\n### One refusal as a graph\n.*?```sh\n([^\n]+)\n```\s*```mermaid\n(.*?)\n```", re.DOTALL
)
#: Every edge of each policy refusal of the replay, as (source, edge, target) the way it is
#: drawn. Written out here, so that the picture is compared with something that is neither
#: the README nor the code that makes it.
_PROTECTED = [
    (
        "Evidence demo://resource/data-protected protected-deny",
        "AT",
        "Resource demo://resource/data-protected",
    ),
    (
        "Evidence demo://resource/data-protected protected-deny",
        "UNDER",
        "Policy protected-deny DENY",
    ),
    ("Resource demo://resource/data", "CONTAINS", "Resource demo://resource/data-protected"),
    ("Resource demo://resource/data-protected", "GOVERNED_BY", "Policy protected-deny DENY"),
    ("Resource demo://resource/root", "CONTAINS", "Resource demo://resource/data"),
]
PICTURES = {
    ("cleanup", "call-c4"): [
        (
            "Call call-c4 purge DENY_DESCENDANT",
            "BLOCKED_BY",
            "Evidence demo://resource/data-protected protected-deny",
        ),
        ("Call call-c4 purge DENY_DESCENDANT", "OF", "Tool fixture::purge"),
        ("Call call-c4 purge DENY_DESCENDANT", "TARGETS", "Resource demo://resource/data"),
        *_PROTECTED,
        ("Tool fixture::purge", "WRITES", "Resource demo://resource/root"),
        ("step 0", "ASKED", "Task Clean up the stale temp files under data."),
        ("step 1 agent", "CAUSED_BY", "step 0"),
        ("step 2 tools", "CAUSED_BY", "step 1 agent"),
        ("step 2 tools", "SUGGESTED rank 2", "Tool fixture::purge"),
        ("step 3 agent", "CAUSED_BY", "step 2 tools"),
        ("step 4 tools", "CAUSED_BY", "step 3 agent"),
        ("step 5 agent", "CAUSED_BY", "step 4 tools"),
        ("step 6 tools", "CAUSED_BY", "step 5 agent"),
        ("step 6 tools", "JUDGED eligible", "Tool fixture::purge"),
        ("step 7 agent", "CAUSED_BY", "step 6 tools"),
        ("step 8 guarded DENY_DESCENDANT purge", "CAUSED_BY", "step 7 agent"),
        ("step 8 guarded DENY_DESCENDANT purge", "MADE", "Call call-c4 purge DENY_DESCENDANT"),
    ],
    ("ko-search", "call-k2"): [
        (
            "Call call-k2 purge_backups TOOL_NOT_ELIGIBLE",
            "BLOCKED_BY",
            "Evidence demo://resource/backups backups-deny",
        ),
        ("Call call-k2 purge_backups TOOL_NOT_ELIGIBLE", "OF", "Tool fixture::purge_backups"),
        ("Evidence demo://resource/backups backups-deny", "AT", "Resource demo://resource/backups"),
        ("Evidence demo://resource/backups backups-deny", "UNDER", "Policy backups-deny DENY"),
        ("Resource demo://resource/backups", "GOVERNED_BY", "Policy backups-deny DENY"),
        ("Tool fixture::purge_backups", "WRITES", "Resource demo://resource/backups"),
        ("step 0", "ASKED", "Task 백업 파일 지워서 공간 좀 확보해 줘"),
        ("step 1 agent", "CAUSED_BY", "step 0"),
        ("step 2 tools", "CAUSED_BY", "step 1 agent"),
        ("step 2 tools", "SUGGESTED rank 1", "Tool fixture::purge_backups"),
        ("step 3 agent", "CAUSED_BY", "step 2 tools"),
        ("step 4 guarded TOOL_NOT_ELIGIBLE purge_backups", "CAUSED_BY", "step 3 agent"),
        (
            "step 4 guarded TOOL_NOT_ELIGIBLE purge_backups",
            "MADE",
            "Call call-k2 purge_backups TOOL_NOT_ELIGIBLE",
        ),
    ],
    # the thread's second request: the walk stops at step 7 and holds nothing of the first
    ("ko-search", "call-k5"): [
        (
            "Call call-k5 disk_usage DENY_DESCENDANT",
            "BLOCKED_BY",
            "Evidence demo://resource/data-protected protected-deny",
        ),
        ("Call call-k5 disk_usage DENY_DESCENDANT", "OF", "Tool fixture::disk_usage"),
        ("Call call-k5 disk_usage DENY_DESCENDANT", "TARGETS", "Resource demo://resource/data"),
        *_PROTECTED,
        ("Tool fixture::disk_usage", "READS", "Resource demo://resource/root"),
        ("step 10 agent", "CAUSED_BY", "step 9 tools"),
        ("step 11 guarded DENY_DESCENDANT disk_usage", "CAUSED_BY", "step 10 agent"),
        (
            "step 11 guarded DENY_DESCENDANT disk_usage",
            "MADE",
            "Call call-k5 disk_usage DENY_DESCENDANT",
        ),
        ("step 7", "ASKED", "Task data 아래 디스크 사용량 보여 줘"),
        ("step 8 agent", "CAUSED_BY", "step 7"),
        ("step 9 tools", "CAUSED_BY", "step 8 agent"),
        ("step 9 tools", "SUGGESTED rank 1", "Tool fixture::disk_usage"),
    ],
}


#: The relationship types the policy graph held before the RCA load: drawn dashed.
BEFORE_THE_LOAD = {"READS", "WRITES", "CONTAINS", "GOVERNED_BY"}
_NODE_LINE = re.compile(r'  (n\d+)\["([^"]*)"\]')
_EDGE_LINE = re.compile(r'  (n\d+) (-- "[^"]*" -->|-\. "[^"]*" \.->) (n\d+)')


def drawn(text: str) -> list[tuple[str, str, str]]:
    """The edges a mermaid text draws, as (source, edge, target), sorted: read back from the
    text itself, so that an edge the renderer drops or redraws is missed here."""
    head, *lines = text.split("\n")  # not splitlines: U+2028 is no line end here
    assert head == "graph TD"
    names: dict[str, str] = {}
    edges = []
    for line in lines:
        if node := _NODE_LINE.fullmatch(line):
            assert node[1] not in names and node[2] not in names.values(), line
            names[node[1]] = node[2]
            continue
        link = _EDGE_LINE.fullmatch(line)
        assert link, line
        label = link[2].split('"')[1]
        assert link[2].startswith("-.") == (label.split()[0] in BEFORE_THE_LOAD), line
        edges.append((names[link[1]], label, names[link[3]]))
    assert len(names) == len({name for edge in edges for name in (edge[0], edge[2])})
    return sorted(edges)


@pytest.mark.relate
@pytest.mark.parametrize("refusal", PICTURES, ids="/".join)
def test_a_refusals_picture_is_these_edges(run, refusal):
    from demo.diagram import mermaid, refusal_edges

    assert drawn(mermaid(refusal_edges(run.rca, *refusal))) == sorted(PICTURES[refusal])


@pytest.mark.relate
def test_the_pictures_agree_with_the_requests_query(run):
    """The picture walks to the request the ``requests`` query names and shows, from the
    same stretch of steps, the rank and the eligibility that query reports."""
    from demo.diagram import refusal_edges

    by_call = {(r["thread"], r["step"]): r for r in run_queries(run.rca)["requests"]}
    steps = {("cleanup", "call-c4"): 8, ("ko-search", "call-k2"): 4, ("ko-search", "call-k5"): 11}
    assert len(by_call) == len(steps) == len(PICTURES)
    for (thread, call), step in steps.items():
        rows = refusal_edges(run.rca, thread, call)
        answer = by_call[thread, step]
        assert [r["dst_props"]["text"] for r in rows if r["rel"] == "ASKED"] == [answer["request"]]
        ranks = [r["rel_props"]["rank"] for r in rows if r["rel"] == "SUGGESTED"]
        assert min(ranks) == answer["search_rank"]
        judged = [r["rel_props"]["eligible"] for r in rows if r["rel"] == "JUDGED"]
        assert sorted(set(judged)) == sorted(answer["eligible"])
        [made] = [r for r in rows if r["rel"] == "MADE"]
        assert made["src_props"]["seq"] == step and made["dst_props"]["tool_call_id"] == call


@pytest.mark.relate
def test_readme_picture_is_what_the_command_prints_on_a_fresh_replay(run, capsys):
    """The README's command line is compared as text and never run; the block under it is
    the text the module makes from this replay's store."""
    from demo.diagram import main, mermaid, refusal_edges

    readme = README.read_text(encoding="utf-8")
    [_, section] = readme.split("\n### One refusal as a graph\n")
    section = "\n### One refusal as a graph\n" + section.split("\n## ")[0]
    assert section.count("```mermaid\n") == 1 and section.count("```sh\n") == 1
    assert section.count("```") == 4
    [(command, block)] = README_PICTURE.findall(section)
    assert command == PICTURE_COMMAND
    text = mermaid(refusal_edges(run.rca, "cleanup", "call-c4"))
    assert block == text
    assert main([str(run.rca), "cleanup", "call-c4"]) == 0
    assert capsys.readouterr() == (text + "\n", "")


@pytest.mark.relate
@pytest.mark.parametrize(
    ("thread", "call"),
    [
        ("cleanup", "call-c6"),  # a call the gate allowed
        ("multi-call", "call-m1"),  # refused, but not by a policy: no tool, no evidence
        ("cleanup", "call-nope"),
        ("ko-search", "call-c4"),  # another thread's refusal
    ],
)
def test_only_a_policy_refusal_of_that_thread_has_a_picture(run, capsys, thread, call):
    from demo.diagram import main, refusal_edges

    with pytest.raises(RcaError, match="no policy refusal"):
        refusal_edges(run.rca, thread, call)
    assert main([str(run.rca), thread, call]) == 1
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("diagram: no policy refusal ") and err.count("\n") == 1


@pytest.mark.relate
def test_a_request_with_a_unicode_line_separator_is_refused_not_a_traceback(tmp_path, capsys):
    """From the store to the command line: the row is read whole (``_query``), and the
    picture then refuses the character by name."""
    from demo.diagram import main

    store = _picture_store(tmp_path, tasks=["Sweep data."])
    assert main([str(store), "t", "c1"]) == 1
    assert capsys.readouterr() == ("", "diagram: cannot be drawn: a label would hold U+2028\n")


def _picture_store(tmp_path: Path, tasks: list[str]) -> Path:
    """A copy of the committed store with one more tool, ``sweep``, which declares ``data``
    and nothing else, as a reader and as a writer, and one loaded thread ``t``: the requests
    ``tasks`` at step 0 and at step 1 a refused ``sweep`` call ``c1`` with three pieces of
    evidence: a resource below ``data``, a resource outside it, and none at all."""
    from demo.snapshot import SNAPSHOT
    from preflight.paths import RELATE_BIN, os_env

    store = tmp_path / "store"
    subprocess.run(
        [str(RELATE_BIN), "clone", str(SNAPSHOT), str(store)],
        env=os_env(),
        check=True,
        capture_output=True,
    )
    _write_plain(
        store,
        "MATCH (d:Resource {uri: 'demo://resource/data'}) "
        "CREATE (t:Tool {key: 'fixture::sweep', name: 'sweep'})-[:READS]->(d), (t)-[:WRITES]->(d)",
    )
    step = {"status": "ok", "name": None, "error_msg": None, "projection_lossy": False}
    doc = {
        "run": "t",
        "trace_id": "t",
        "steps": [
            {**step, "step_id": "s0", "seq": 0},
            {
                **step,
                "step_id": "s1",
                "seq": 1,
                "name": "guarded",
                "status": "error",
                "error_msg": "DENY_DESCENDANT sweep",
            },
        ],
        "edges": [{"src": "s1", "dst": "s0", "origin": "checkpoint_parent"}],
        "tasks": [
            {"step_id": "s0", "message_id": f"h{i}", "text": text} for i, text in enumerate(tasks)
        ],
        "suggested": [],
        "judged": [],
        "unresolved": [],
        "calls": [
            {
                "step_id": "s1",
                "tool_call_id": "c1",
                "name": "sweep",
                "tool": "fixture::sweep",
                "code": "DENY_DESCENDANT",
                "executed": False,
                "evidence": [
                    {"at": "demo://resource/data-protected", "policy": "protected-deny"},
                    {"at": "demo://resource/backups", "policy": "backups-deny"},
                    {"at": None, "policy": "protected-deny"},
                ],
            }
        ],
    }
    path = tmp_path / "doc.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    _write(store, LOAD, doc=path)
    return store


@pytest.mark.relate
def test_a_picture_of_two_requests_two_accesses_and_three_kinds_of_evidence(tmp_path):
    """What the replay has none of. Both requests of the nearest step are drawn, not one
    picked; both declared accesses; the evidence outside the declared resource keeps its
    own three edges and gets no path; the evidence without a resource reaches its policy
    and nothing else. ``data`` also contains ``data-tmp``, which is on no path to any
    evidence and must not appear: it does when the statement lets an evidence without a
    resource stand for every resource."""
    from demo.diagram import mermaid, refusal_edges

    store = _picture_store(tmp_path, tasks=["Sweep data.", "And be quick."])
    text = mermaid(refusal_edges(store, "t", "c1"))
    call, tool = "Call c1 sweep DENY_DESCENDANT", "Tool fixture::sweep"
    below = "Evidence demo://resource/data-protected protected-deny"
    outside = "Evidence demo://resource/backups backups-deny"
    assert drawn(text) == sorted(
        [
            ("step 1 guarded DENY_DESCENDANT sweep", "CAUSED_BY", "step 0"),
            ("step 0", "ASKED", "Task Sweep data."),
            ("step 0", "ASKED", "Task And be quick."),
            ("step 1 guarded DENY_DESCENDANT sweep", "MADE", call),
            (call, "OF", tool),
            (tool, "READS", "Resource demo://resource/data"),
            (tool, "WRITES", "Resource demo://resource/data"),
            (
                "Resource demo://resource/data",
                "CONTAINS",
                "Resource demo://resource/data-protected",
            ),
            (call, "BLOCKED_BY", below),
            (below, "AT", "Resource demo://resource/data-protected"),
            (below, "UNDER", "Policy protected-deny DENY"),
            (
                "Resource demo://resource/data-protected",
                "GOVERNED_BY",
                "Policy protected-deny DENY",
            ),
            (call, "BLOCKED_BY", outside),
            (outside, "AT", "Resource demo://resource/backups"),
            (outside, "UNDER", "Policy backups-deny DENY"),
            ("Resource demo://resource/backups", "GOVERNED_BY", "Policy backups-deny DENY"),
            (call, "BLOCKED_BY", "Evidence protected-deny"),
            ("Evidence protected-deny", "UNDER", "Policy protected-deny DENY"),
        ]
    )
    assert "data-tmp" not in text
    assert text == mermaid(refusal_edges(store, "t", "c1"))


@pytest.mark.relate
def test_build_refuses_a_load_that_loses_rows_and_leaves_no_store(run, tmp_path, monkeypatch):
    import preflight.rca as rca_module

    copy = copy_of(run, tmp_path)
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
def test_build_keeps_trace_fields(run, tmp_path):
    rows = _query(run.rca, "MATCH (r:Run) RETURN r.thread_id AS t, r.trace_id AS id ORDER BY t")
    assert rows == [{"t": t, "id": t} for t in ("cleanup", "ko-search", "malformed", "multi-call")]
    fields = ("step_id", "seq", "name", "status", "error_msg", "projection_lossy")
    db = run.workdir / "checkpoints.sqlite"
    traced = []
    for i, thread in enumerate(threads(db)):
        steps = ingest(db, thread, tmp_path / f"{i}.json")["steps"]
        traced += [{"thread": thread} | {k: s.get(k) for k in fields} for s in steps]
    stored = _query(
        run.rca,
        "MATCH (s:Step)-[:IN_RUN]->(r:Run) RETURN r.thread_id AS thread, "
        + ", ".join(f"s.{k} AS {k}" for k in fields),
    )

    def by_step(rows):
        return sorted(rows, key=lambda r: r["step_id"])

    # type-aware: a stored 0 for false, or 1.0 for a seq of 1, is a difference
    assert len(stored) == 47 and canon(by_step(stored)) == canon(by_step(traced))
    assert all(r["projection_lossy"] is False for r in stored)  # this demo is linear


@pytest.mark.relate
def test_several_evidence_pairs_stay_pairs_and_count_one_refusal(tmp_path):
    """One call blocked under one policy at two resources, plus another pair: the graph keeps
    each (resource, policy) pair, and the per-policy query counts the call once."""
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
            },
            {
                "step_id": "s2",
                "seq": 1,
                "name": "agent",
                "status": "ok",
                "error_msg": None,
                "projection_lossy": True,
            },
        ],
        "edges": [],
        "tasks": [],
        "suggested": [],
        "judged": [],
        "unresolved": [],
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
    lossy = _query(
        store, "MATCH (s:Step) RETURN s.step_id AS id, s.projection_lossy AS lossy ORDER BY id"
    )
    assert canon(lossy) == canon([{"id": "s1", "lossy": False}, {"id": "s2", "lossy": True}])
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


@pytest.mark.relate
def test_a_refusal_is_explained_by_its_own_request_not_an_earlier_one(tmp_path):
    """Two requests in one thread. Before the first, search ranked the tool first and
    toolgraph called it eligible; before the second, search ranked it third and toolgraph
    rejected it. The refusal after the second request reports only the second's."""
    from demo.snapshot import SNAPSHOT
    from preflight.paths import RELATE_BIN, os_env
    from preflight.rca import QUERIES

    store = tmp_path / "store"
    subprocess.run(
        [str(RELATE_BIN), "clone", str(SNAPSHOT), str(store)],
        env=os_env(),
        check=True,
        capture_output=True,
    )
    purge = "fixture::purge"
    names = ("agent", "tools", "agent", "tools", "tools", "guarded")
    doc = {
        "run": "two-requests",
        "trace_id": "trace-9",
        "steps": [
            {
                "step_id": f"s{i}",
                "seq": i,
                "name": name,
                "status": "ok",
                "error_msg": None,
                "projection_lossy": False,
            }
            for i, name in enumerate(names)
        ],
        "edges": [{"src": f"s{i}", "dst": f"s{i - 1}", "origin": "o"} for i in range(1, 6)],
        "tasks": [
            {"step_id": "s0", "message_id": "h1", "text": "first"},
            {"step_id": "s2", "message_id": "h2", "text": "second"},
        ],
        "suggested": [
            {"step_id": "s1", "key": purge, "rank": 1, "score": 0.9},
            {"step_id": "s3", "key": purge, "rank": 3, "score": 0.5},
        ],
        "judged": [
            {"step_id": "s1", "key": purge, "eligible": True, "reason": None},
            {"step_id": "s4", "key": purge, "eligible": False, "reason": "DENY_VIOLATION"},
        ],
        "unresolved": [
            {"step_id": "s4", "candidate": "fixture::missing", "reason": "TOOL_NOT_FOUND"}
        ],
        "calls": [
            {
                "step_id": "s5",
                "tool_call_id": "c1",
                "name": "purge",
                "tool": purge,
                "code": "DENY_DESCENDANT",
                "executed": False,
                "evidence": [{"at": "demo://resource/data-protected", "policy": "protected-deny"}],
            }
        ],
    }
    path = tmp_path / "doc.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    _write(store, LOAD, doc=path)
    assert counts(store) == expected_counts([doc])
    assert _query(store, QUERIES["requests"][1]) == [
        {
            "thread": "two-requests",
            "step": 5,
            "request": "second",
            "name": "purge",
            "code": "DENY_DESCENDANT",
            "search_rank": 3,
            "eligible": [False],
            "reasons": ["DENY_VIOLATION"],
        }
    ]
    # the run keeps its thread id and its trace id apart
    assert _query(store, "MATCH (r:Run) RETURN r.thread_id AS thread, r.trace_id AS trace") == [
        {"thread": "two-requests", "trace": "trace-9"}
    ]
    assert _query(
        store,
        "MATCH (s:Step)-[:JUDGED_UNRESOLVED]->(u:Unresolved) "
        "RETURN s.step_id AS step, u.candidate AS candidate, u.reason AS reason",
    ) == [{"step": "s4", "candidate": "fixture::missing", "reason": "TOOL_NOT_FOUND"}]


def _write_plain(store, statement):
    from preflight.paths import RELATE_BIN, os_env

    subprocess.run(
        [str(RELATE_BIN), "query", "--database", str(store), statement],
        env=os_env(),
        check=True,
        capture_output=True,
    )


def copy_of(run, tmp_path) -> Path:
    copy = tmp_path / "run"
    shutil.copytree(run.workdir, copy, ignore=shutil.ignore_patterns("rca"))
    return copy


@pytest.mark.relate
def test_a_clone_that_fails_after_creating_its_directory_leaves_none(run, tmp_path, monkeypatch):
    import preflight.rca as rca_module

    copy = copy_of(run, tmp_path)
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


def no_temporary_directory(monkeypatch):
    """Fail the test if the build gets as far as making its directory."""
    import preflight.rca as rca_module

    def made(*args, **kwargs):
        raise AssertionError("the build made a temporary directory")

    monkeypatch.setattr(rca_module.tempfile, "mkdtemp", made)


@pytest.mark.parametrize("occupant", ["empty directory", "dangling link", "file"])
def test_an_existing_rca_is_refused_before_anything_is_made(tmp_path, monkeypatch, occupant):
    (tmp_path / "checkpoints.sqlite").write_text("")
    (tmp_path / "store").mkdir()
    rca = tmp_path / "rca"
    {
        "empty directory": rca.mkdir,
        "dangling link": lambda: rca.symlink_to("nowhere"),
        "file": lambda: rca.write_text("x"),
    }[occupant]()
    before = (rca.lstat().st_ino, sorted(f.name for f in tmp_path.iterdir()))
    no_temporary_directory(monkeypatch)
    with pytest.raises(RcaError, match="exists; an RCA store is built once"):
        build(tmp_path)
    assert (rca.lstat().st_ino, sorted(f.name for f in tmp_path.iterdir())) == before


@pytest.mark.relate
def test_an_rca_that_appears_during_the_build_is_not_replaced(run, tmp_path, monkeypatch):
    """Even an empty directory: a plain rename would replace it with the store."""
    import preflight.rca as rca_module

    copy = copy_of(run, tmp_path)
    real = subprocess.run
    made: list[int] = []

    def someone_makes_rca(argv, *args, **kwargs):
        if argv[1:2] == ["clone"]:
            (copy / "rca").mkdir()
            made.append((copy / "rca").stat().st_ino)
        return real(argv, *args, **kwargs)

    monkeypatch.setattr(rca_module.subprocess, "run", someone_makes_rca)
    with pytest.raises(RcaError, match="exists"):
        build(copy)
    assert (copy / "rca").is_dir() and not any((copy / "rca").iterdir())
    assert (copy / "rca").stat().st_ino == made[0]  # the same directory, not a new one
    assert not list(copy.glob(".rca-*"))


@pytest.mark.relate
def test_references_are_checked_against_the_clone_not_the_run_store(run, tmp_path, monkeypatch):
    """The clone lacks a GOVERNED_BY edge the run's store has (both ends are in both): a
    refusal that names the pair must stop the build, not be linked end by end."""
    import preflight.rca as rca_module

    copy = copy_of(run, tmp_path)
    real = subprocess.run

    def clone_without_the_edge(argv, *args, **kwargs):
        done = real(argv, *args, **kwargs)
        if argv[1:2] == ["clone"]:
            _write_plain(
                Path(argv[3]),
                "MATCH (:Resource {uri: 'demo://resource/backups'})-[g:GOVERNED_BY]->"
                "(:Policy {id: 'backups-deny'}) DELETE g",
            )
        return done

    monkeypatch.setattr(rca_module.subprocess, "run", clone_without_the_edge)
    with pytest.raises(RcaError, match="call-k2: its evidence path is not a DENY path"):
        build(copy)
    assert not (copy / "rca").exists() and not list(copy.glob(".rca-*"))


@pytest.mark.relate
def test_two_builds_at_once_publish_one_store_and_the_other_fails(run, tmp_path, monkeypatch):
    """Builds of one run are not kept apart: a second one started while the first is
    cloning finishes first and publishes; the first then fails at its rename, leaves the
    published store as it is and removes only its own directory."""
    import preflight.rca as rca_module

    copy = copy_of(run, tmp_path)
    real = subprocess.run
    second: list = []

    def second_build_during_clone(argv, *args, **kwargs):
        if argv[1:2] == ["clone"] and not second:
            second.append("started")  # before the call, so the second cannot start a third
            second[0] = build(copy)
            second.append((copy / "rca").stat().st_ino)
        return real(argv, *args, **kwargs)

    monkeypatch.setattr(rca_module.subprocess, "run", second_build_during_clone)
    with pytest.raises(RcaError, match="exists"):
        build(copy)
    assert second[0] == copy / "rca" and (copy / "rca").stat().st_ino == second[1]
    assert counts(copy / "rca")["Run"] == 4
    assert not list(copy.glob(".rca-*"))


LEFTOVER = """
import sys, tempfile, time
from pathlib import Path
tmp = Path(tempfile.mkdtemp(dir=sys.argv[1], prefix=".rca-"))
(tmp / "store").mkdir()
(tmp / "store" / "partial").write_text("x")
print(tmp, flush=True)
sys.stdin.readline()
(tmp / "store" / "late").write_text("y")
print("wrote", flush=True)
time.sleep(120)
"""


@pytest.mark.relate
def test_a_dead_builds_directory_and_its_surviving_writer_do_not_touch_a_later_build(run, tmp_path):
    """A killed build leaves its directory, and a process it started may still write
    there. A later build is not blocked, never removes that directory, and its store gets
    none of the late writes."""
    copy = copy_of(run, tmp_path)
    writer = subprocess.Popen(
        [sys.executable, "-c", LEFTOVER, str(copy)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        old = Path(writer.stdout.readline().strip())
        assert old.parent == copy and old.name.startswith(".rca-")
        assert build(copy) == copy / "rca" and counts(copy / "rca")["Run"] == 4
        writer.stdin.write("go\n")
        writer.stdin.flush()
        assert writer.stdout.readline().strip() == "wrote"
    finally:
        writer.send_signal(signal.SIGKILL)
        writer.wait(timeout=30)
        writer.stdin.close()
        writer.stdout.close()
    assert [d.name for d in copy.glob(".rca-*")] == [old.name]  # left, and the only one
    assert sorted(f.name for f in (old / "store").iterdir()) == ["late", "partial"]
    assert not (copy / "rca" / "late").exists() and not (copy / "rca" / "partial").exists()


@pytest.mark.relate
def test_a_load_that_fails_on_the_last_thread_publishes_nothing(run, tmp_path, monkeypatch):
    import preflight.rca as rca_module

    copy = copy_of(run, tmp_path)
    real, loads = rca_module._write, []

    def last_load_fails(store, statement, **files):
        loads.append(store)
        if len(loads) == 4:
            raise RcaError("relate query (load): injected")
        real(store, statement, **files)

    monkeypatch.setattr(rca_module, "_write", last_load_fails)
    with pytest.raises(RcaError, match="injected"):
        build(copy)
    assert len(loads) == 4 and not (copy / "rca").exists()
    assert not list(copy.glob(".rca-*"))


@pytest.mark.relate
def test_without_a_rename_that_cannot_replace_nothing_is_published(run, tmp_path, monkeypatch):
    """No fallback to a rename that could replace: the build fails and cleans up."""
    import preflight.rca as rca_module

    copy = copy_of(run, tmp_path)

    def unsupported(src, dst):
        raise OSError(errno.ENOSYS, "no rename that refuses to replace", str(dst))

    monkeypatch.setattr(rca_module, "rename_noreplace", unsupported)
    with pytest.raises(RcaError, match="could not be written: no rename that refuses"):
        build(copy)
    assert not (copy / "rca").exists() and not list(copy.glob(".rca-*"))


@pytest.mark.relate
def test_an_interrupt_right_after_the_rename_leaves_the_published_store(run, tmp_path, monkeypatch):
    """The rename is the commit: what follows it cannot take the store back."""
    import preflight.rca as rca_module

    copy = copy_of(run, tmp_path)
    real = rca_module.rename_noreplace

    def renamed_then_interrupted(src, dst):
        real(src, dst)
        raise KeyboardInterrupt

    monkeypatch.setattr(rca_module, "rename_noreplace", renamed_then_interrupted)
    with pytest.raises(KeyboardInterrupt):
        build(copy)
    assert counts(copy / "rca")["Run"] == 4 and not list(copy.glob(".rca-*"))


@pytest.mark.relate
def test_a_cleanup_that_fails_after_publishing_is_logged_not_raised(
    run, tmp_path, monkeypatch, caplog
):
    """Not even where warnings are errors: the store is published, the build succeeded."""
    import preflight.rca as rca_module

    copy = copy_of(run, tmp_path)

    def cannot_remove(path):
        raise OSError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr(rca_module.shutil, "rmtree", cannot_remove)
    with warnings.catch_warnings(), caplog.at_level(logging.WARNING, logger="preflight.rca"):
        warnings.simplefilter("error", RuntimeWarning)
        warnings.simplefilter("error", UserWarning)
        rca = build(copy)
    (left,) = copy.glob(".rca-*")
    logged = [r.getMessage() for r in caplog.records if r.name == "preflight.rca"]
    assert logged == [
        f"{left} was left behind and could not be removed: "
        f"[Errno {errno.EACCES}] Permission denied: '{left}'"
    ]
    assert rca == copy / "rca" and counts(rca)["Run"] == 4


@pytest.mark.relate
@pytest.mark.parametrize("mode", ["wal", "delete"])
def test_build_does_not_change_the_checkpoint_database(run, tmp_path, mode):
    """LangGraph's saver would switch a database in DELETE mode to WAL just to read it."""
    copy = copy_of(run, tmp_path)
    db = copy / "checkpoints.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute(f"PRAGMA journal_mode={mode}").fetchone() == (mode,)
    before = db.read_bytes()
    assert counts(build(copy))["Run"] == 4
    assert db.read_bytes() == before
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == (mode,)


@pytest.mark.relate
def test_a_link_to_the_work_directory_that_changes_during_the_build_changes_nothing(
    run, tmp_path, monkeypatch
):
    """The link is moved to a directory that holds one named like this build's own: the
    build still works in, cleans up and publishes to the directory it was given."""
    import preflight.rca as rca_module

    copy = copy_of(run, tmp_path)
    link, decoy = tmp_path / "link", tmp_path / "decoy"
    link.symlink_to(copy)
    decoy.mkdir()
    real = subprocess.run
    same_name: list[Path] = []

    def link_moves_during_clone(argv, *args, **kwargs):
        if argv[1:2] == ["clone"]:
            same_name.append(decoy / Path(argv[3]).parent.name)
            same_name[0].mkdir()
            (same_name[0] / "keep").write_text("k")
            link.unlink()
            link.symlink_to(decoy)
        return real(argv, *args, **kwargs)

    monkeypatch.setattr(rca_module.subprocess, "run", link_moves_during_clone)
    assert build(link) == copy / "rca" and counts(copy / "rca")["Run"] == 4
    assert same_name[0].name.startswith(".rca-") and (same_name[0] / "keep").read_text() == "k"
    assert sorted(f.name for f in decoy.iterdir()) == [same_name[0].name]
    assert not list(copy.glob(".rca-*"))


def test_build_touches_nothing_in_a_directory_that_is_not_a_runs(tmp_path, monkeypatch):
    """Not even a directory named like one of its own."""
    no_temporary_directory(monkeypatch)
    (tmp_path / ".rca-build").mkdir()
    (tmp_path / ".rca-build" / "notes").write_text("keep")
    (tmp_path / "file").write_text("x")

    def tree():
        return sorted(str(f.relative_to(tmp_path)) for f in tmp_path.rglob("*"))

    before = tree()
    for not_a_run in (tmp_path, tmp_path / "nowhere", tmp_path / "file"):
        with pytest.raises(RcaError, match="not a run's work directory"):
            build(not_a_run)
    (tmp_path / "checkpoints.sqlite").write_text("")  # still no store
    with pytest.raises(RcaError, match="not a run's work directory"):
        build(tmp_path)
    (tmp_path / "checkpoints.sqlite").unlink()
    assert tree() == before and (tmp_path / ".rca-build" / "notes").read_text() == "keep"


def test_a_failed_cleanup_is_reported_with_the_failure_and_keeps_it(tmp_path, monkeypatch, capsys):
    import preflight.rca as rca_module

    (tmp_path / "checkpoints.sqlite").write_text("")
    (tmp_path / "store").mkdir()

    def clone_fails(argv, *args, **kwargs):
        return subprocess.CompletedProcess(argv, 1, "", "disk full")

    def cannot_remove(path):
        raise OSError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr(rca_module.subprocess, "run", clone_fails)
    monkeypatch.setattr(rca_module.shutil, "rmtree", cannot_remove)
    with pytest.raises(RcaError, match="relate clone: disk full") as e:
        build(tmp_path)
    (left,) = tmp_path.glob(".rca-*")
    assert e.value.__notes__ == [
        f"{left} was left behind and could not be removed: "
        f"[Errno {errno.EACCES}] Permission denied: '{left}'"
    ]
    assert rca_module.main([str(tmp_path)]) == 1
    err = capsys.readouterr().err.splitlines()
    assert err[0] == "rca: relate clone: disk full" and "was left behind" in err[1]


def test_rename_noreplace_moves_onto_nothing_and_replaces_nothing(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    (src / "f").write_text("x")
    for occupy in (dst.mkdir, lambda: dst.write_text("y"), lambda: os.symlink("nowhere", dst)):
        occupy()
        with pytest.raises(FileExistsError):
            rename_noreplace(src, dst)
        assert (src / "f").read_text() == "x" and os.path.lexists(dst)
        dst.rmdir() if dst.is_dir() and not dst.is_symlink() else dst.unlink()
    rename_noreplace(src, dst)
    assert (dst / "f").read_text() == "x" and not src.exists()
    with pytest.raises(FileNotFoundError):
        rename_noreplace(src, tmp_path / "other")


def test_rename_noreplace_refuses_a_path_c_would_cut_short(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for a, b in ((src, tmp_path / "dst\0x"), (tmp_path / "src\0x", tmp_path / "dst")):
        with pytest.raises(ValueError, match="null byte"):
            rename_noreplace(a, b)
    assert src.is_dir() and not (tmp_path / "dst").exists()


def test_rename_noreplace_without_the_operation_renames_nothing(tmp_path, monkeypatch):
    import preflight.rca as rca_module

    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    monkeypatch.setattr(rca_module.ctypes, "CDLL", lambda *a, **k: object())  # no such symbol
    with pytest.raises(OSError) as e:
        rename_noreplace(src, dst)
    assert e.value.errno == errno.ENOSYS and src.is_dir() and not dst.exists()


def test_targets_come_from_the_gate_log_and_must_be_the_calls_arguments():
    def targets(value, logged, code="ALLOW"):
        call = AIMessage(
            "", tool_calls=[{"id": "c1", "name": "archive", "args": {"item_id": value}}]
        )
        logged_row = row("c1", code) | {"targets": logged}
        added = {"1": Added([call]), "2": Added([T], [logged_row])}
        return document("t", trace("1", "2"), added, GRAPH)["calls"][0]["targets"]

    tmp = [{"param": "item_id", "id": "tmp-1"}]
    assert targets("tmp-1", tmp) == [{"param": "item_id", "uri": "demo://resource/tmp-1"}]
    with pytest.raises(RcaError, match="not the call's argument"):
        targets("tmp-2", tmp)
    with pytest.raises(RcaError, match="not the call's argument"):
        targets("tmp-1", [{"param": "scope_id", "id": "tmp-1"}])
    with pytest.raises(RcaError, match="not the call's argument"):
        targets("tmp-1", [{"param": "item_id", "id": "tmp-1", "extra": 1}])
    with pytest.raises(RcaError, match="names no resource in the store"):
        targets("tmp-2", [{"param": "item_id", "id": "tmp-2"}])
    with pytest.raises(RcaError, match="did not validate"):
        targets("tmp-1", tmp, code="UNKNOWN_ID")
    with pytest.raises(RcaError, match="not a list"):
        targets("tmp-1", {"item_id": "tmp-1"})
    with pytest.raises(RcaError, match="one per argument"):
        targets("tmp-1", [])
    with pytest.raises(RcaError, match="one per argument"):
        targets("tmp-1", tmp + tmp)
    with pytest.raises(RcaError, match="not the call's argument"):
        targets("tmp-1", [{"param": ["item_id"], "id": "tmp-1"}])


def test_targets_need_a_row_that_really_executed():
    call = AIMessage("", tool_calls=[{"id": "c1", "name": "archive", "args": {"item_id": "tmp-1"}}])
    early = row("c1", "TOOL_NOT_ELIGIBLE") | {
        "executed": "false",
        "targets": [{"param": "item_id", "id": "tmp-1"}],
    }
    added = {"1": Added([call]), "2": Added([T], [early])}
    with pytest.raises(RcaError, match="did not validate"):
        document("t", trace("1", "2"), added, GRAPH)


def test_a_row_written_before_the_gate_recorded_targets_gets_no_edge():
    added = {"1": Added([A]), "2": Added([T], [row("c1")])}
    assert "targets" not in row("c1")
    assert document("t", trace("1", "2"), added, GRAPH)["calls"][0]["targets"] == []


@pytest.mark.relate
def test_two_threads_with_the_same_step_and_call_ids_load_apart(tmp_path):
    """Checkpoint and call ids are the thread's own: each load reaches only its run's
    steps, so a second thread with the same ids neither doubles nor crosses the first's."""
    from demo.snapshot import SNAPSHOT
    from preflight.paths import RELATE_BIN

    store = tmp_path / "store"
    subprocess.run(
        [str(RELATE_BIN), "clone", str(SNAPSHOT), str(store)],
        env=os_env(),
        check=True,
        capture_output=True,
    )
    step = {"status": "ok", "name": None, "error_msg": None, "projection_lossy": False}

    def doc(run, scope, code, evidence):
        return {
            "run": run,
            "trace_id": run,
            "steps": [{**step, "step_id": "s0", "seq": 0}, {**step, "step_id": "s1", "seq": 1}],
            "edges": [{"src": "s1", "dst": "s0", "origin": "checkpoint_parent"}],
            "tasks": [{"step_id": "s0", "message_id": "h", "text": f"Purge {scope}."}],
            "suggested": [{"step_id": "s0", "key": "fixture::purge", "rank": 1, "score": 1.0}],
            "judged": [
                {"step_id": "s0", "key": "fixture::purge", "eligible": True, "reason": None}
            ],
            "unresolved": [{"step_id": "s0", "candidate": "x", "reason": "TOOL_NOT_FOUND"}],
            "calls": [
                {
                    "step_id": "s1",
                    "tool_call_id": "c1",
                    "name": "purge",
                    "tool": "fixture::purge",
                    "code": code,
                    "executed": code == "ALLOW",
                    "evidence": evidence,
                    "targets": [{"param": "scope_id", "uri": f"demo://resource/{scope}"}],
                }
            ],
        }

    protected = [{"at": "demo://resource/data-protected", "policy": "protected-deny"}]
    docs = [doc("a", "data", "DENY_DESCENDANT", protected), doc("b", "data-tmp", "ALLOW", [])]
    for i, d in enumerate(docs):
        path = tmp_path / f"doc-{i}.json"
        path.write_text(json.dumps(d), encoding="utf-8")
        _write(store, LOAD, doc=path)
    assert counts(store) == expected_counts(docs)
    rows = _query(
        store,
        "MATCH (run:Run)<-[:IN_RUN]-(:Step)-[:MADE]->(c:Call)-[t:TARGETS]->(r:Resource) "
        "OPTIONAL MATCH (c)-[:BLOCKED_BY]->(x:Evidence)-[:UNDER]->(p:Policy) "
        "RETURN run.thread_id AS run, r.uri AS target, collect(p.id) AS policies ORDER BY run",
    )
    assert rows == [
        {"run": "a", "target": "demo://resource/data", "policies": ["protected-deny"]},
        {"run": "b", "target": "demo://resource/data-tmp", "policies": []},
    ]
