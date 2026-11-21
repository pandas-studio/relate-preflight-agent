"""The demo graph pieces that need no server: routing, the guarded node, the scripted model."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest
import yaml
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END
from mcp import types

import demo.__main__ as demo_main
from demo.agent import READ_TOOLS, Guarded, UnanswerableTurn, route
from demo.replay import (
    NOT_REGULAR,
    ReplayError,
    ReplayMismatch,
    ScriptedModel,
    error_history,
    expected_errors,
    expected_gate_log,
    expected_rows,
    load_replay,
    manifest,
    normalize,
    same,
    stored_rows,
    token_leaks,
)
from preflight import approval
from preflight.gate import Verdict, refuse
from preflight.rca import QUERIES, RcaError

REPLAY = Path(__file__).resolve().parent.parent / "demo" / "replays" / "cleanup.yaml"


def ai(*calls, id="ai-x"):
    return AIMessage(
        id=id,
        content="",
        tool_calls=[{"id": c[0], "name": c[1], "args": c[2], "type": "tool_call"} for c in calls],
    )


def state(message):
    return {"messages": [HumanMessage("t"), message], "gate_log": []}


def test_route():
    assert route(state(AIMessage(content="done"))) == END
    for name in READ_TOOLS:
        assert route(state(ai(("c", name, {})))) == "tools"
    assert route(state(ai(("c", "archive", {"item_id": "tmp-1"})))) == "guarded"
    assert route(state(ai(("c", "write_cypher", {})))) == "guarded"
    # two read tools in one turn still go to the gate, which refuses both
    assert route(state(ai(("a", "get_schema", {}), ("b", "read_cypher", {})))) == "guarded"


class FakeGate:
    def __init__(self, check: Verdict, recheck: Verdict | None = None):
        self._check, self._recheck = check, recheck
        self.calls: list[tuple] = []

    async def check(self, key, args):
        self.calls.append(("check", key, args))
        return self._check

    async def recheck(self, key, verdict):
        self.calls.append(("recheck", key))
        return self._recheck or verdict


class FakeSession:
    def __init__(self, result: types.CallToolResult | None = None):
        self.result = result or types.CallToolResult(
            content=[types.TextContent(type="text", text='{"archived": ["tmp-1"]}')],
            structuredContent={"archived": ["tmp-1"]},
        )
        self.calls: list[tuple] = []

    async def call_tool(self, name, args, meta=None):
        self.calls.append((name, args, meta))
        return self.result


ALLOW = Verdict(True, "ALLOW", token="tok.sig", graph_generation=3)


def run(node, message):
    return asyncio.run(node(state(message)))


def body(out, i=0):
    return json.loads(out["messages"][i].content)


def test_multi_call_executes_nothing():
    gate, session = FakeGate(ALLOW), FakeSession()
    out = run(
        Guarded(gate, session), ai(("a", "archive", {"item_id": "tmp-1"}), ("b", "get_schema", {}))
    )
    assert [(m.tool_call_id, m.name, m.status) for m in out["messages"]] == [
        ("a", "archive", "error"),
        ("b", "get_schema", "error"),
    ]
    assert [body(out, i)["code"] for i in (0, 1)] == ["MULTI_CALL", "MULTI_CALL"]
    assert gate.calls == [] and session.calls == []
    assert [r["code"] for r in out["gate_log"]] == ["MULTI_CALL", "MULTI_CALL"]


def test_refusal_is_not_executed_and_carries_evidence():
    ev = ({"at": "demo://resource/data-protected", "policy": "protected-deny"},)
    gate, session = FakeGate(refuse("DENY_DESCENDANT", "d", ev)), FakeSession()
    out = run(Guarded(gate, session), ai(("a", "purge", {"scope_id": "data"})))
    assert session.calls == []
    assert gate.calls == [("check", "fixture::purge", {"scope_id": "data"})]
    assert out["messages"][0].status == "error"
    assert body(out) == {
        "allow": False,
        "code": "DENY_DESCENDANT",
        "detail": "d",
        "evidence": list(ev),
    }
    assert out["gate_log"][0]["executed"] is False


def test_recheck_refusal_is_not_executed():
    gate, session = FakeGate(ALLOW, refuse("GRAPH_CHANGED", "moved")), FakeSession()
    out = run(Guarded(gate, session), ai(("a", "archive", {"item_id": "tmp-1"})))
    assert session.calls == []
    assert body(out)["code"] == "GRAPH_CHANGED"


def test_allowed_call_sends_the_token_in_meta_only():
    seen = []
    gate, session = FakeGate(ALLOW), FakeSession()
    out = run(
        Guarded(gate, session, on_token=seen.append), ai(("a", "archive", {"item_id": "tmp-1"}))
    )
    assert session.calls == [("archive", {"item_id": "tmp-1"}, {approval.META_KEY: "tok.sig"})]
    assert seen == ["tok.sig"]
    assert body(out) == {"allow": True, "code": "ALLOW", "result": {"archived": ["tmp-1"]}}
    assert "tok" not in json.dumps(out["gate_log"]) + out["messages"][0].content


def test_server_refusal_keeps_its_code():
    err = types.CallToolResult(
        content=[types.TextContent(type="text", text='{"code": "TOKEN_EXPIRED", "detail": "x"}')],
        isError=True,
    )
    out = run(
        Guarded(FakeGate(ALLOW), FakeSession(err)), ai(("a", "archive", {"item_id": "tmp-1"}))
    )
    assert out["messages"][0].status == "error"
    assert body(out)["code"] == "TOKEN_EXPIRED"
    assert out["gate_log"][0]["executed"] is True  # the server was asked


def test_unknown_tool_is_refused_without_asking_anyone():
    gate, session = FakeGate(ALLOW), FakeSession()
    out = run(Guarded(gate, session), ai(("a", "write_cypher", {"statement": "CREATE (n)"})))
    assert body(out)["code"] == "UNKNOWN_TOOL"
    assert gate.calls == [] and session.calls == []


# --- the replay file and the scripted model ---


def test_repo_replay_loads():
    replay = load_replay(REPLAY)
    assert replay.source == "scripted"
    assert [t.id for t in replay.threads] == ["multi-call", "malformed", "ko-search", "cleanup"]
    malformed = replay.threads[1].steps[0].ai
    assert [c["id"] for c in malformed.invalid_tool_calls] == ["call-x2"]


def _write(tmp_path, data) -> Path:
    path = tmp_path / "r.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


UUID = "5edb8288-e157-40ca-b2a7-74b356e6a3b3"
FILES = {"dirs": [], "files": {}}


def _thread(steps, files=FILES):
    thread = {"id": "t", "task": "do it", "steps": steps, "files": files}
    return {"source": "scripted", "threads": [thread]}


GOOD = {"allow": True, "code": "ALLOW", "result": {"archived": ["tmp-1"]}}
CALL = {"id": "ai-1", "tool_calls": [{"id": "c1", "name": "archive", "args": {"item_id": "tmp-1"}}]}
ROW = {"tool_call_id": "c1", "name": "archive", "status": "success", "content": GOOD}
DONE = {"id": "ai-2", "content": "ok"}


@pytest.mark.parametrize(
    "data, message",
    [
        ({"source": "made-up", "threads": []}, "source"),
        (_thread([{"ai": CALL}]), "last step"),
        (_thread([{"ai": CALL}, {"ai": DONE}]), "must answer"),
        (
            _thread([{"ai": CALL}, {"expect": [ROW | {"tool_call_id": "c9"}], "ai": DONE}]),
            "must answer",
        ),
        (_thread([{"ai": CALL}, {"expect": [ROW | {"code": "ALLOW"}], "ai": DONE}]), "exactly"),
        (_thread([{"ai": CALL}, {"expect": [{"tool_call_id": "c1"}], "ai": DONE}]), "exactly"),
        (_thread([{"ai": CALL}, {"expect": [ROW], "ai": DONE}], files=None), "files"),
        (_thread([{"ai": CALL}, {"expect": [ROW], "ai": DONE}], files={"files": {}}), "files"),
        # a later human turn: only after a final answer, and never without one
        (_thread([{"ai": DONE}, {"ai": DONE}]), "starts a task"),
        (_thread([{"ai": CALL}, {"task": "more", "ai": DONE}]), "must answer"),
        (_thread([{"ai": CALL}, {"expect": [ROW], "task": "more", "ai": DONE}]), "only"),
        (_thread([{"task": "first", "ai": DONE}]), "only"),
        (_thread([{"ai": DONE}, {"task": "", "ai": DONE}]), "only"),
        (_thread([{"ai": DONE}, {"task": 1, "ai": DONE}]), "starts a task"),
        (
            {
                "source": "scripted",
                "threads": [_thread([{"ai": DONE}])["threads"][0] | {"executed": None}],
            },
            "executed must be a list",
        ),
    ],
)
def test_malformed_replays_are_refused(tmp_path, data, message):
    with pytest.raises(ReplayError, match=message):
        load_replay(_write(tmp_path, data))


@pytest.mark.parametrize(
    "old, new, message",
    [
        # YAML allows keys of two types; json.dumps cannot sort them, so neither the
        # check nor the story could handle the call
        ("item_id: tmp-1", "item_id: {1: x, b: y}", "t: must be JSON values under string keys"),
        ("item_id: tmp-1", "item_id: .nan", "t: must be JSON values under string keys"),
        ("- tmp-1", "- {2: x, c: y}", "t: must be JSON values under string keys"),
        ("task: do it", "task: {1: x, b: y}", "t: must be JSON values under string keys"),
        # a turn's content that is not text
        ("content: ok", "content: [{type: text, text: 3}]", "t step 1: the turn's content"),
        ("content: ok", "content: 3", "t step 1: the turn's content"),
    ],
)
def test_a_value_the_run_could_not_compare_or_print_is_refused_at_load(tmp_path, old, new, message):
    text = yaml.safe_dump(_thread([{"ai": CALL}, {"expect": [ROW], "ai": DONE}]), sort_keys=False)
    assert text.count(old) == 1, text
    good, bad = tmp_path / "good.yaml", tmp_path / "bad.yaml"
    good.write_text(text, encoding="utf-8")
    bad.write_text(text.replace(old, new), encoding="utf-8")
    assert load_replay(good).threads[0].id == "t"
    with pytest.raises(ReplayError, match=message):
        load_replay(bad)


def _model(tmp_path):
    data = _thread([{"ai": CALL}, {"expect": [ROW], "ai": DONE}])
    thread = load_replay(_write(tmp_path, data)).threads[0]
    return ScriptedModel(thread=thread, instance_id=UUID)


def tool(content, **over):
    fields = {"tool_call_id": "c1", "name": "archive", "status": "success"} | over
    text = content if isinstance(content, str) else json.dumps(content)
    return ToolMessage(content=text, **fields)


def test_scripted_model_follows_a_matching_run(tmp_path):
    model = _model(tmp_path)
    first = model.invoke([HumanMessage("do it")])
    assert first.id == "ai-1" and first.tool_calls[0]["id"] == "c1"
    second = model.invoke([HumanMessage("do it"), first, tool(GOOD)])
    assert (second.id, second.content) == ("ai-2", "ok")
    with pytest.raises(ReplayMismatch, match="after the last step"):
        model.invoke([HumanMessage("do it"), first, tool(GOOD), second])


@pytest.mark.parametrize(
    "message",
    [
        tool(GOOD, tool_call_id="c2"),
        tool(GOOD, name="purge"),
        tool(GOOD, status="error"),
        tool(GOOD | {"code": "DENY_ANCESTOR"}),
        tool(GOOD | {"allow": False}),  # Codex R1: a field outside the old projection
        tool(GOOD | {"detail": "extra"}),
        tool(GOOD | {"result": {"archived": []}}),
        tool(GOOD | {"evidence": [{"at": "x", "policy": "y"}]}),
        tool("not json"),
    ],
)
def test_scripted_model_stops_on_a_diverging_result(tmp_path, message):
    model = _model(tmp_path)
    first = model.invoke([HumanMessage("do it")])
    with pytest.raises(ReplayMismatch, match="tool results differ"):
        model.invoke([HumanMessage("do it"), first, message])


def test_scripted_model_stops_on_a_missing_or_extra_result(tmp_path):
    model = _model(tmp_path)
    first = model.invoke([HumanMessage("do it")])
    with pytest.raises(ReplayMismatch):
        model.invoke([HumanMessage("do it"), first])
    model = _model(tmp_path)
    first = model.invoke([HumanMessage("do it")])
    with pytest.raises(ReplayMismatch, match="tool results differ"):
        model.invoke([HumanMessage("do it"), first, tool(GOOD), tool(GOOD)])


def test_scripted_model_checks_the_task(tmp_path):
    with pytest.raises(ReplayMismatch, match="task"):
        _model(tmp_path).invoke([HumanMessage("something else")])


TWO_TURNS = _thread([{"ai": DONE}, {"task": "and then", "ai": DONE | {"id": "ai-3"}}])


def test_a_later_turn_is_its_own_human_message(tmp_path):
    thread = load_replay(_write(tmp_path, TWO_TURNS)).threads[0]
    assert [(h.id, h.content) for h in thread.humans] == [
        ("human-t", "do it"),
        ("human-t-2", "and then"),
    ]
    assert [(r["type"], r.get("id")) for r in expected_rows(thread)] == [
        ("human", "human-t"),
        ("ai", "ai-2"),
        ("human", "human-t-2"),
        ("ai", "ai-3"),
    ]
    with pytest.raises(ValueError, match="starts no human turn"):
        load_replay(
            _write(tmp_path, _thread([{"ai": CALL}, {"expect": [ROW], "ai": DONE}]))
        ).threads[0].human_at(1)


def test_scripted_model_checks_a_later_task(tmp_path):
    thread = load_replay(_write(tmp_path, TWO_TURNS)).threads[0]
    model = ScriptedModel(thread=thread, instance_id=UUID)
    first = model.invoke([HumanMessage("do it")])
    with pytest.raises(ReplayMismatch, match="step 1: input does not end with the task"):
        model.invoke([HumanMessage("do it"), first, HumanMessage("something else")])
    model = ScriptedModel(thread=thread, instance_id=UUID)
    first = model.invoke([HumanMessage("do it")])
    with pytest.raises(ReplayMismatch, match="step 1: input does not end with the task"):
        model.invoke([HumanMessage("do it"), first])  # the answer, but no new message
    model = ScriptedModel(thread=thread, instance_id=UUID)
    first = model.invoke([HumanMessage("do it")])
    second = model.invoke([HumanMessage("do it"), first, HumanMessage("and then")])
    assert second.id == "ai-3"


def test_comparison_is_json_typed():
    # Codex R2: Python equality took 0 for false and true for 1
    assert same({"allow": False, "count": 1}, {"allow": False, "count": 1})
    assert not same({"allow": 0}, {"allow": False})
    assert not same({"count": True}, {"count": 1})
    assert not same({"count": 1.0}, {"count": 1})


@pytest.mark.parametrize(
    "message",
    [
        tool(GOOD | {"allow": 1}),
        tool({"allow": True, "code": "ALLOW", "result": {"archived": [1]}}),
    ],
)
def test_scripted_model_tells_json_types_apart(tmp_path, message):
    model = _model(tmp_path)
    first = model.invoke([HumanMessage("do it")])
    with pytest.raises(ReplayMismatch, match="tool results differ"):
        model.invoke([HumanMessage("do it"), first, message])


OTHER = "11111111-2222-4333-8444-555555555555"


def test_normalize_read_cypher_drops_only_its_measured_timings():
    body = {"elapsed_ms": 0.1, "plan_cache": "miss", "rows": [{"elapsed_ms": 1}], "audit_ms": 2}
    assert normalize("read_cypher", body, UUID) == {"rows": [{"elapsed_ms": 1}], "audit_ms": 2}
    # Codex R2: another tool's *_ms key (here a schema label) is never dropped
    schema = {"audit_ms": {"type": "node", "count": 1}}
    assert normalize("get_schema", schema, UUID) == schema
    assert normalize("archive", {"plan_cache": "x"}, UUID) == {"plan_cache": "x"}


def test_normalize_replaces_only_this_runs_instance_id():
    body = {"graph_instance_id": UUID, "graph_state": {"instance_id": UUID, "generation": 2}}
    assert normalize("eligible_tools", body, UUID) == {
        "graph_instance_id": "<instance>",
        "graph_state": {"instance_id": "<instance>", "generation": 2},
    }
    # Codex R2: two different ids must not both become the placeholder
    mixed = {"graph_instance_id": UUID, "graph_state": {"instance_id": OTHER}}
    assert normalize("eligible_tools", mixed, UUID) == {
        "graph_instance_id": "<instance>",
        "graph_state": {"instance_id": OTHER},
    }
    # only toolgraph's tools are touched
    assert normalize("get_schema", {"instance_id": UUID}, UUID) == {"instance_id": UUID}


def test_manifest_sees_contents_extra_files_and_symlinks(tmp_path):
    (tmp_path / "tree").mkdir()
    (tmp_path / "tree" / "a").write_text("demo file a\n")
    expected = {"dirs": ["tree"], "files": {"tree/a": "demo file a\n"}}
    assert manifest(tmp_path) == expected
    (tmp_path / "tree" / "a").write_text("")
    assert manifest(tmp_path) != expected
    (tmp_path / "tree" / "a").write_text("demo file a\n")
    (tmp_path / "tree" / "b").write_text("x")
    assert manifest(tmp_path) != expected
    (tmp_path / "tree" / "b").unlink()
    (tmp_path / "tree" / "link").symlink_to(tmp_path / "tree" / "a")
    (tmp_path / "dirlink").symlink_to(tmp_path / "tree", target_is_directory=True)
    got = manifest(tmp_path)
    assert got["files"]["tree/link"] == NOT_REGULAR
    assert got["files"]["dirlink"] == NOT_REGULAR and "dirlink" not in got["dirs"]
    (tmp_path / "tree" / "link").unlink()
    (tmp_path / "dirlink").unlink()
    (tmp_path / "tree" / "a").write_bytes(b"\xff")
    assert manifest(tmp_path)["files"]["tree/a"].startswith("<not utf-8: sha256 ")


def test_manifest_fails_on_a_directory_it_cannot_read(tmp_path):
    hidden = tmp_path / "archive"
    hidden.mkdir()
    (hidden / "x").write_text("unexpected")
    hidden.chmod(0)
    try:
        with pytest.raises(PermissionError):
            manifest(tmp_path)
    finally:
        hidden.chmod(0o700)


def test_expected_gate_log_follows_routing():
    replay = load_replay(REPLAY)
    multi, malformed, ko, cleanup = (expected_gate_log(t) for t in replay.threads)
    assert [(r["tool_call_id"], r["code"], r["args"]) for r in malformed] == [
        ("call-x1", "MULTI_CALL", {"item_id": "tmp-2"}),
        ("call-x2", "MULTI_CALL", '{"scope_id": '),
        ("call-x3", "INVALID_CALL", '{"item_id": tmp-2}'),
    ]
    assert [(r["tool_call_id"], r["tool"], r["code"], r["executed"]) for r in multi] == [
        ("call-m1", None, "MULTI_CALL", False),
        ("call-m2", None, "MULTI_CALL", False),
    ]
    assert [(r["tool_call_id"], r["tool"], r["code"], r["executed"]) for r in cleanup] == [
        ("call-c4", "fixture::purge", "DENY_DESCENDANT", False),
        ("call-c5", "fixture::list_stale", "ALLOW", True),
        ("call-c6", "fixture::archive", "ALLOW", True),
        ("call-c7", "fixture::purge", "ALLOW", True),
    ]
    # search_tools is a read tool: its calls never reach the guarded node
    assert [(r["tool_call_id"], r["tool"], r["code"], r["executed"]) for r in ko] == [
        ("call-k2", "fixture::purge_backups", "TOOL_NOT_ELIGIBLE", False),
        ("call-k5", "fixture::disk_usage", "DENY_DESCENDANT", False),
        ("call-k6", "fixture::disk_usage", "ALLOW", True),
    ]
    assert cleanup[0]["evidence"] == [
        {"at": "demo://resource/data-protected", "policy": "protected-deny"}
    ]


def test_token_leaks_finds_a_token_or_its_signature(tmp_path):
    token = approval.issue(
        approval.new_key(), tool="fixture::archive", args={}, table_digest="d", graph_generation=1
    )
    clean, whole, sig = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    clean.write_bytes(b"nothing here")
    whole.write_bytes(b"x" + token.encode() + b"y")
    sig.write_bytes(token.rsplit(".", 1)[1].encode())
    assert token_leaks([clean, tmp_path / "missing"], [token]) == []
    assert token in token_leaks([whole], [token])
    assert token_leaks([sig], [token]) == [token.rsplit(".", 1)[1]]


def with_invalid(message: AIMessage, *invalid: tuple) -> AIMessage:
    message.invalid_tool_calls = [
        {"id": i, "name": n, "args": raw, "error": "bad json", "type": "invalid_tool_call"}
        for i, n, raw in invalid
    ]
    return message


def test_invalid_calls_count_toward_the_one_call_rule():
    # Codex R3: a valid archive next to a malformed purge must not run
    mixed = with_invalid(ai(("a", "archive", {"item_id": "tmp-1"})), ("b", "purge", "{oops"))
    assert route(state(mixed)) == "guarded"
    gate, session = FakeGate(ALLOW), FakeSession()
    out = run(Guarded(gate, session), mixed)
    assert [(m.tool_call_id, body(out, i)["code"]) for i, m in enumerate(out["messages"])] == [
        ("a", "MULTI_CALL"),
        ("b", "MULTI_CALL"),
    ]
    assert gate.calls == [] and session.calls == []
    # a valid read tool next to a malformed call does not go to the ToolNode either
    read = with_invalid(ai(("a", "get_schema", {})), ("b", "read_cypher", "{"))
    assert route(state(read)) == "guarded"


def test_a_single_invalid_call_is_refused_without_asking_anyone():
    only = with_invalid(AIMessage(id="x", content=""), ("bad", "archive", "{"))
    assert route(state(only)) == "guarded"  # not END: the call needs an answer
    gate, session = FakeGate(ALLOW), FakeSession()
    out = run(Guarded(gate, session), only)
    assert (out["messages"][0].tool_call_id, body(out)["code"]) == ("bad", "INVALID_CALL")
    assert out["messages"][0].status == "error"
    assert gate.calls == [] and session.calls == []


@pytest.mark.parametrize(
    "message",
    [
        # Codex R4: an id-less call cannot be answered; no id is made up for it
        with_invalid(AIMessage(id="x", content=""), (None, "archive", "{")),
        with_invalid(ai(("invalid-0", "archive", {"item_id": "tmp-1"})), (None, "purge", "{")),
        # two calls sharing an id would get two replies under it
        with_invalid(ai(("dup", "archive", {"item_id": "tmp-1"})), ("dup", "purge", "{")),
        ai(("dup", "archive", {"item_id": "tmp-1"}), ("dup", "get_schema", {})),
    ],
)
def test_unanswerable_turns_stop_before_anything_runs(message):
    with pytest.raises(UnanswerableTurn):
        route(state(message))
    gate, session = FakeGate(ALLOW), FakeSession()
    with pytest.raises(UnanswerableTurn):
        run(Guarded(gate, session), message)
    assert gate.calls == [] and session.calls == []


def test_stored_rows_see_dropped_metadata():
    thread = load_replay(REPLAY).threads[0]
    live = [thread.human] + [s.ai for s in thread.steps]
    # (tool messages left out: only the AI rows are compared here)
    rows = [r for r in stored_rows(live, UUID) if r["type"] != "tool"]
    want = [r for r in expected_rows(thread) if r["type"] != "tool"]
    assert rows == want
    assert want[1]["response_metadata"] == {"replay": "ai-m1"}
    stripped = [m.model_copy(update={"response_metadata": {}}) for m in live]
    assert [r for r in stored_rows(stripped, UUID) if r["type"] != "tool"] != want


# --- the error channel trace readers mark failures by ---


def test_guarded_sets_the_error_channel_only_when_a_turn_fails():
    err = types.CallToolResult(
        content=[types.TextContent(type="text", text='{"code": "TOKEN_EXPIRED", "detail": "x"}')],
        isError=True,
    )
    ev = ({"at": "demo://resource/data-protected", "policy": "protected-deny"},)
    archive = ai(("a", "archive", {"item_id": "tmp-1"}))
    cases = [
        (
            FakeGate(refuse("DENY_DESCENDANT", "d", ev)),
            FakeSession(),
            ai(("a", "purge", {})),
            "DENY_DESCENDANT purge",
        ),
        (
            FakeGate(ALLOW, refuse("GRAPH_CHANGED", "moved")),
            FakeSession(),
            archive,
            "GRAPH_CHANGED archive",
        ),
        (FakeGate(ALLOW), FakeSession(err), archive, "TOKEN_EXPIRED archive"),
        (
            FakeGate(ALLOW),
            FakeSession(),
            ai(("a", "write_cypher", {})),
            "UNKNOWN_TOOL write_cypher",
        ),
        (
            FakeGate(ALLOW),
            FakeSession(),
            with_invalid(AIMessage(id="x", content=""), ("b", "archive", "{")),
            "INVALID_CALL archive",
        ),
        (
            FakeGate(ALLOW),
            FakeSession(),
            ai(("a", "archive", {}), ("b", "get_schema", {})),
            "MULTI_CALL",
        ),
    ]
    for gate, session, message, expected in cases:
        assert run(Guarded(gate, session), message)["error"] == expected
    allowed = run(Guarded(FakeGate(ALLOW), FakeSession()), archive)
    assert "error" not in allowed  # an allowed turn leaves the channel alone
    assert "tok" not in json.dumps({k: v for k, v in allowed.items() if k != "messages"})


def test_expected_errors_follow_the_repo_replay():
    threads = {t.id: expected_errors(t) for t in load_replay(REPLAY).threads}
    assert threads == {
        "multi-call": [{"error": "MULTI_CALL", "rows": ["call-m1", "call-m2"]}],
        "malformed": [
            {"error": "MULTI_CALL", "rows": ["call-x1", "call-x2"]},
            {"error": "INVALID_CALL archive", "rows": ["call-x3"]},
        ],
        "ko-search": [
            {"error": "TOOL_NOT_ELIGIBLE purge_backups", "rows": ["call-k2"]},
            {"error": "DENY_DESCENDANT disk_usage", "rows": ["call-k5"]},
        ],
        "cleanup": [{"error": "DENY_DESCENDANT purge", "rows": ["call-c4"]}],
    }


def test_error_history_sees_a_held_uncleared_or_late_error():
    a, b, c = ({"tool_call_id": i} for i in "abc")
    on_time = [
        (None, []),
        (None, []),
        ("A x", [a]),
        (None, [a]),
        ("B y", [a, b, c]),
        (None, [a, b, c]),
    ]
    assert error_history(on_time) == {
        "set": [{"error": "A x", "rows": ["a"]}, {"error": "B y", "rows": ["b", "c"]}],
        "held": 0,
        "last": None,
    }
    # the same values one checkpoint late: set, held and last alone would not tell
    late = [(None, []), (None, [a]), ("A x", [a]), (None, [a])]
    assert error_history(late) == {"set": [{"error": "A x", "rows": []}], "held": 0, "last": None}
    # not cleared by the next turn: the second failure would read as the same one
    kept = [(None, []), ("A x", [a]), ("A x", [a]), ("B y", [a, b])]
    assert error_history(kept) == {
        "set": [{"error": "A x", "rows": ["a"]}],
        "held": 2,
        "last": "B y",
    }
    assert error_history([]) == {"set": [], "held": 0, "last": None}


# --- the RCA stage of a replay (demo/__main__.py run_rca), without a store ---

ANSWERS = {
    "refusals": [{"call": "c1", "policy": "p", "step": 2}],
    "requests": [{"eligible": [True], "search_rank": 1}],
    "policies": [{"policy": "p", "refusals": 1}],
}


def _stage(monkeypatch, tmp_path, answers=ANSWERS, build_error=None, query_error=None):
    """run_rca with a build that makes ``<workdir>/rca`` and queries that answer ``answers``."""

    def build(workdir):
        if build_error:
            raise build_error
        (workdir / "rca").mkdir()
        return workdir / "rca"

    def run_queries(store):
        if query_error:
            raise query_error
        return answers

    monkeypatch.setattr(demo_main, "build", build)
    monkeypatch.setattr(demo_main, "run_queries", run_queries)
    report = demo_main.Report()
    return report, lambda expected, check=True: demo_main.run_rca(tmp_path, expected, check, report)


def test_the_replay_file_states_every_rca_question():
    assert sorted(load_replay(REPLAY).rca) == sorted(QUERIES)


def test_rca_stage_passes_when_every_question_has_the_files_rows(monkeypatch, tmp_path, capsys):
    report, stage = _stage(monkeypatch, tmp_path)
    assert stage(json.loads(json.dumps(ANSWERS))) == tmp_path / "rca"
    assert report.failures == [] and report.passed == 4
    out = capsys.readouterr().out
    assert "[ok]" not in out  # a passed check is counted, and printed only under --verbose
    lines = out.splitlines()
    at = lines.index(QUERIES["refusals"][0])
    assert lines[at + 1 : at + 3] == ["  step  call  policy", "  2     c1    p"]
    assert all(QUERIES[name][0] in lines for name in ANSWERS)


@pytest.mark.parametrize(
    "change, failed",
    [
        # one value of one row
        (lambda e: e["refusals"][0].update(policy="q"), ["rca: refusals"]),
        # a JSON type: the rank as a string, true as 1
        (lambda e: e["requests"][0].update(search_rank="1"), ["rca: requests"]),
        (lambda e: e["requests"][0].update(eligible=[1]), ["rca: requests"]),
        # a row the store does not return, and a row the file does not expect
        (lambda e: e["policies"].append({"policy": "r", "refusals": 1}), ["rca: policies"]),
        (lambda e: e["refusals"].clear(), ["rca: refusals"]),
        # a question the file leaves out, and one the store is not asked
        (lambda e: e.pop("policies"), ["rca: questions answered", "rca: policies"]),
        (lambda e: e.update(extra=[]), ["rca: questions answered"]),
    ],
)
def test_rca_stage_fails_on_any_difference_from_the_file(monkeypatch, tmp_path, change, failed):
    expected = json.loads(json.dumps(ANSWERS))
    change(expected)
    report, stage = _stage(monkeypatch, tmp_path)
    stage(expected)
    assert report.failures == failed


def test_rca_stage_under_check_fails_a_file_without_an_rca_section(monkeypatch, tmp_path):
    report, stage = _stage(monkeypatch, tmp_path)
    stage(None)
    assert report.failures == ["rca: questions answered", *(f"rca: {n}" for n in ANSWERS)]


def test_rca_stage_without_check_prints_the_answers(monkeypatch, tmp_path, capsys):
    report, stage = _stage(monkeypatch, tmp_path)
    assert stage(None, check=False) == tmp_path / "rca"
    assert report.failures == []
    lines = capsys.readouterr().out.splitlines()
    at = lines.index(QUERIES["requests"][0])
    assert lines[at + 1 : at + 3] == ["  search_rank  eligible", "  1            [true]"]
    assert report.passed == 0  # nothing was compared


def test_a_failed_build_fails_the_run_with_its_notes(monkeypatch, tmp_path, capsys):
    error = RcaError("no clone")
    error.add_note("a directory was left behind")
    report, stage = _stage(monkeypatch, tmp_path, build_error=error)
    assert stage(ANSWERS) is None
    assert report.failures == ["rca"]
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["[FAIL] rca: no clone", "[FAIL] rca: a directory was left behind"]


def test_a_failed_query_fails_the_run_and_keeps_the_published_store(monkeypatch, tmp_path):
    report, stage = _stage(monkeypatch, tmp_path, query_error=RcaError("relate query: no"))
    assert stage(ANSWERS) == tmp_path / "rca"
    assert report.failures == ["rca"]
    assert (tmp_path / "rca").is_dir()


@pytest.mark.parametrize(
    "rca",
    [
        [],
        "refusals",
        {"refusals": {}},
        {"refusals": ["row"]},
        {1: []},
        # values the comparison could not handle: refused at load, before any run
        {"refusals": [{"search_rank": float("nan")}]},
        {"refusals": [{1: "a", "b": 2}]},
    ],
)
def test_a_malformed_rca_section_is_refused(tmp_path, rca):
    data = _thread([{"ai": DONE}]) | {"rca": rca}
    with pytest.raises(ReplayError, match="rca must be"):
        load_replay(_write(tmp_path, data))


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError(2, "No such file or directory", "tracegraph"),
        json.JSONDecodeError("x", "", 0),
        sqlite3.OperationalError("no such table: checkpoints"),
        RuntimeError("anything else"),
    ],
)
def test_whatever_the_rca_stage_raises_fails_the_run_by_name(monkeypatch, tmp_path, error, capsys):
    """Not only an RcaError: the stage reports it, so the run still reaches its RESULT line."""
    report, stage = _stage(monkeypatch, tmp_path, build_error=error)
    assert stage(ANSWERS) is None
    assert report.failures == ["rca"]
    assert capsys.readouterr().out.startswith(f"[FAIL] rca: {type(error).__name__}: ")
    report, stage = _stage(monkeypatch, tmp_path, query_error=error)
    assert stage(ANSWERS) == tmp_path / "rca"
    assert report.failures == ["rca"] and (tmp_path / "rca").is_dir()


def test_an_answer_the_comparison_cannot_handle_fails_the_run(monkeypatch, tmp_path, capsys):
    """A row with an infinity (JSON's 1e400): comparing raises, inside the stage's boundary."""
    answers = ANSWERS | {"requests": [{"search_rank": float("inf")}]}
    report, stage = _stage(monkeypatch, tmp_path, answers=answers)
    assert stage(json.loads(json.dumps(ANSWERS))) == tmp_path / "rca"
    assert report.failures == ["rca"]
    assert "[FAIL] rca: ValueError: " in capsys.readouterr().out


@pytest.mark.parametrize("flag", ["--rca", "--check"])
def test_rca_and_check_need_a_replay(flag, capsys, monkeypatch):
    def started(*args, **kwargs):  # a live run costs money: never start one from here
        raise AssertionError("the run started")

    monkeypatch.setattr(demo_main, "run_live", started)
    monkeypatch.setattr(demo_main, "run_replay", started)
    with pytest.raises(SystemExit) as stop:
        demo_main.main(["--live", "task", flag])
    assert stop.value.code == 2
    assert f"{flag} needs --replay" in capsys.readouterr().err


def test_readme_shows_the_lines_a_replay_ends_with(capsys):
    demo_main.print_store(Path("demo-run"))
    demo_main.print_rca(Path("demo-run") / "rca")
    readme = (REPLAY.parent.parent.parent / "README.md").read_text(encoding="utf-8")
    # the checks line with its count is compared with a real run in test_replay_e2e.py
    ends = "checks: 38 ok (--verbose prints each)\nRESULT: PASS\n" + capsys.readouterr().out
    assert "```text\n" + ends + "```\n" in readme


# --- the run's checks (demo/__main__.py Report) ---


def test_a_passed_check_is_counted_and_printed_only_when_verbose(capsys):
    quiet, loud = demo_main.Report(), demo_main.Report(verbose=True)
    for report in (quiet, loud):
        report.expect("a: one", {"n": 1}, {"n": 1})
        report.expect("a: two", [], [])
    assert capsys.readouterr().out.splitlines() == ['[ok] a: one: {"n": 1}', "[ok] a: two: []"]
    assert (quiet.passed, quiet.failures) == (loud.passed, loud.failures) == (2, [])
    assert quiet.summary() == "checks: 2 ok (--verbose prints each)"
    assert loud.summary() == "checks: 2 ok"


@pytest.mark.parametrize("verbose", [False, True])
def test_a_failed_check_is_always_printed_with_what_was_expected(verbose, capsys):
    report = demo_main.Report(verbose)
    report.expect("a: one", {"n": 1}, {"n": 1})
    report.expect("a: two", {"n": 1}, {"n": 1.0})
    lines = capsys.readouterr().out.splitlines()
    assert lines[-2:] == ['[FAIL] a: two: {"n": 1}', '       expected: {"n": 1.0}']
    assert (report.passed, report.failures) == (1, ["a: two"])
    assert report.summary() == "checks: 1 ok, 1 failed"


# --- a thread's story in a run (demo/__main__.py print_story) ---


def test_a_story_is_printed_and_one_that_cannot_be_built_fails_the_run_on_one_line(capsys):
    same_files = {"dirs": [], "files": {}}
    good = {"messages": [HumanMessage("hi"), AIMessage("done")], "gate_log": []}
    report = demo_main.Report()
    demo_main.print_story("t", "scripted", good, same_files, same_files, report)
    assert capsys.readouterr().out.splitlines() == [
        "── t ── model turns: scripted ──",
        "user   hi",
        "agent  done",
        "files  unchanged",
    ]
    assert report.failures == []
    # a reply with no call before it, in a thread whose id holds a line break
    bad = {"messages": [ToolMessage("x\nRESULT: PASS", tool_call_id="c\n1")], "gate_log": []}
    demo_main.print_story("t\nRESULT: PASS", "scripted", bad, same_files, same_files, report)
    out = capsys.readouterr().out
    assert out.splitlines() == [
        "[FAIL] t\\nRESULT: PASS: no story: ToolMessage where a request or a model turn belongs"
    ]
    assert report.failures == ["t\\nRESULT: PASS: story"]
    assert report.summary().splitlines() == ["checks: 0 ok, 1 failed"]


# --- what a run needs installed (demo/__main__.py missing_prerequisites) ---

PROGRAMS = {
    "RELATE_BIN": ("Relate CLI", "scripts/install-relate.sh"),
    "TOOLGRAPH_BIN": ("toolgraph", "uv sync --frozen --project envs/toolgraph"),
    "TRACEGRAPH": ("tracegraph", "uv sync --frozen"),
}


def _programs(monkeypatch, tmp_path, **state) -> dict[str, Path]:
    """The three programs as files under ``tmp_path``: each ``ok`` unless ``state`` says
    ``missing``, ``dir`` or ``plain`` (a file without the execute bit)."""
    paths = {}
    (tmp_path / "bin").mkdir()
    for name in PROGRAMS:
        path = tmp_path / "bin" / name.lower()
        kind = state.get(name, "ok")
        if kind == "dir":
            path.mkdir()
        elif kind != "missing":
            path.write_text("#!/bin/sh\n")
            path.chmod(0o755 if kind == "ok" else 0o644)
        monkeypatch.setattr(demo_main, name, path)
        paths[name] = path
    return paths


def _never_started(monkeypatch):
    def started(*args, **kwargs):  # a live run costs money: never start one from here
        raise AssertionError("the run started")

    monkeypatch.setattr(demo_main, "run_live", started)
    monkeypatch.setattr(demo_main, "run_replay", started)
    monkeypatch.setattr(demo_main.tempfile, "mkdtemp", started)


@pytest.mark.parametrize(
    "mode, state, named",
    [
        (["--replay", str(REPLAY)], {"RELATE_BIN": "missing"}, ["RELATE_BIN"]),
        (["--replay", str(REPLAY)], {"TOOLGRAPH_BIN": "missing"}, ["TOOLGRAPH_BIN"]),
        (["--replay", str(REPLAY)], {"RELATE_BIN": "dir"}, ["RELATE_BIN"]),
        (
            ["--replay", str(REPLAY), "--check", "--rca"],
            {"RELATE_BIN": "missing", "TOOLGRAPH_BIN": "missing", "TRACEGRAPH": "missing"},
            ["RELATE_BIN", "TOOLGRAPH_BIN", "TRACEGRAPH"],
        ),
        (["--replay", str(REPLAY), "--rca"], {"TRACEGRAPH": "dir"}, ["TRACEGRAPH"]),
        (["--live", "task"], {"TOOLGRAPH_BIN": "missing"}, ["TOOLGRAPH_BIN"]),
    ],
)
@pytest.mark.parametrize("given", [True, False])
def test_a_missing_program_stops_the_run_before_any_directory(
    mode, state, named, given, monkeypatch, tmp_path, capsys
):
    paths = _programs(monkeypatch, tmp_path, **state)
    _never_started(monkeypatch)
    workdir = tmp_path / "work"
    assert demo_main.main(mode + (["--workdir", str(workdir)] if given else [])) == 2
    assert not workdir.exists()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == [
        f"{PROGRAMS[n][0]} not found ({paths[n]}): run {PROGRAMS[n][1]}" for n in named
    ]


def test_a_program_without_the_execute_bit_is_told_apart(monkeypatch, tmp_path, capsys):
    paths = _programs(monkeypatch, tmp_path, RELATE_BIN="plain", TOOLGRAPH_BIN="plain")
    _never_started(monkeypatch)
    assert demo_main.main(["--replay", str(REPLAY), "--workdir", str(tmp_path / "work")]) == 2
    assert not (tmp_path / "work").exists()
    assert capsys.readouterr().err.splitlines() == [
        f"Relate CLI is not executable ({paths['RELATE_BIN']}): run chmod +x {paths['RELATE_BIN']}",
        f"toolgraph is not executable ({paths['TOOLGRAPH_BIN']}): "
        f"run chmod +x {paths['TOOLGRAPH_BIN']}",
    ]


def test_a_program_inside_the_repository_is_named_from_its_root(monkeypatch):
    monkeypatch.setattr(demo_main, "RELATE_BIN", demo_main.REPO / "no such dir" / "relate")
    monkeypatch.setattr(demo_main, "TOOLGRAPH_BIN", Path(__file__))  # a file, never executable
    monkeypatch.setattr(demo_main, "TRACEGRAPH", demo_main.REPO / "nope")
    assert demo_main.missing_prerequisites(rca=False) == [
        "Relate CLI not found (no such dir/relate): run scripts/install-relate.sh",
        "toolgraph is not executable (tests/test_replay_unit.py): "
        "run chmod +x tests/test_replay_unit.py",
    ]


@pytest.mark.parametrize("rca", [False, True])
def test_tracegraph_is_needed_only_for_the_rca_stage(rca, monkeypatch, tmp_path, capsys):
    """And a run with everything installed starts, with the flags it was given."""
    _programs(monkeypatch, tmp_path, TRACEGRAPH="missing")
    seen = []

    async def run_replay(*args):
        seen.append(args)
        return 0

    monkeypatch.setattr(demo_main, "run_replay", run_replay)
    workdir = tmp_path / "work"
    argv = ["--replay", str(REPLAY), "--verbose", "--workdir", str(workdir)]
    assert demo_main.main(argv + (["--rca"] if rca else [])) == (2 if rca else 0)
    assert seen == ([] if rca else [(REPLAY, workdir, False, False, True)])
    assert ("tracegraph not found" in capsys.readouterr().err) is rca
