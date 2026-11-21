"""demo/story.py: a thread's lines and a query's table, from hand-made run values (no server)."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from demo.story import StoryError, files_line, show, table, thread_lines

SAME = {"dirs": ["archive", "tree"], "files": {"tree/a": "a\n"}}


def ai(text, *calls, invalid=()):
    return AIMessage(
        content=text,
        tool_calls=[{"id": i, "name": n, "args": a, "type": "tool_call"} for i, n, a in calls],
        invalid_tool_calls=[
            {"id": i, "name": n, "args": a, "error": None, "type": "invalid_tool_call"}
            for i, n, a in invalid
        ],
    )


def reply(call_id, name, body, ok=True):
    content = body if isinstance(body, str | list) else json.dumps(body)
    return ToolMessage(
        content=content, tool_call_id=call_id, name=name, status="success" if ok else "error"
    )


def row(call_id, code, *, tool="fixture::purge", evidence=(), executed=False, args=None):
    return {
        "tool_call_id": call_id,
        "tool": tool,
        "args": args,
        "code": code,
        "evidence": list(evidence),
        "executed": executed,
    }


def lines(messages, gate_log=(), before=SAME, after=SAME, thread="t", source="scripted"):
    return thread_lines(thread, source, list(messages), list(gate_log), before, after)


def test_a_thread_is_its_requests_turns_calls_and_files():
    out = lines(
        [
            HumanMessage("Clean up."),
            ai("Purging.", ("c1", "purge", {"scope_id": "data-tmp"})),
            reply("c1", "purge", {"allow": True, "code": "ALLOW", "result": {"purged": ["tmp-2"]}}),
            ai("Done."),
        ],
        [row("c1", "ALLOW", executed=True)],
    )
    assert out == [
        "── t ── model turns: scripted ──",
        "user   Clean up.",
        "agent  Purging.",
        "         purge(scope_id=data-tmp)  ran  purged: tmp-2",
        "agent  Done.",
        "files  unchanged",
    ]


def test_a_gate_refusal_shows_the_gates_sentence_and_every_evidence_row():
    refused = {
        "allow": False,
        "code": "DENY_DESCENDANT",
        "detail": "scope_id=data contains resources under a DENY policy",
        "evidence": [],
    }
    evidence = [
        {"at": "demo://resource/data-protected", "policy": "protected-deny"},
        {"path": "(purge) -WRITES-> (r) -GOVERNED_BY-> (p:DENY)"},
        {"at": "demo://resource/x", "policy": "p", "more": 1},
        {"at": 3, "policy": "p"},
    ]
    out = lines(
        [ai("", ("c1", "purge", {"scope_id": "data"})), reply("c1", "purge", refused, ok=False)],
        [row("c1", "DENY_DESCENDANT", evidence=evidence)],
    )
    assert out[1:-1] == [
        "         purge(scope_id=data)  REFUSED DENY_DESCENDANT",
        "           scope_id=data contains resources under a DENY policy",
        "           demo://resource/data-protected -GOVERNED_BY-> protected-deny",
        "           (purge) -WRITES-> (r) -GOVERNED_BY-> (p:DENY)",
        '           {"at": "demo://resource/x", "more": 1, "policy": "p"}',
        '           {"at": 3, "policy": "p"}',
    ]


def test_the_line_follows_the_gate_log_not_the_reply():
    refused = {"allow": False, "code": "DENY_DESCENDANT", "detail": "d", "evidence": []}
    messages = [ai("", ("c1", "purge", {"scope_id": "data"})), reply("c1", "purge", refused, False)]
    as_run = lines(messages, [row("c1", "DENY_DESCENDANT")])
    other = lines(messages, [row("c1", "DENY_ANCESTOR", evidence=[{"path": "p"}])])
    assert as_run[1] == "         purge(scope_id=data)  REFUSED DENY_DESCENDANT"
    assert other[1:4] == [
        "         purge(scope_id=data)  REFUSED DENY_ANCESTOR",
        "           d",
        "           p",
    ]


@pytest.mark.parametrize(
    "body, said",
    [
        ({"allow": False, "code": "TOKEN_EXPIRED", "detail": "approval expired"}, True),
        ({"allow": False, "code": "SERVER_ERROR", "detail": ""}, False),
    ],
)
def test_a_call_the_server_failed_is_neither_ran_nor_refused(body, said):
    out = lines(
        [ai("", ("c1", "archive", {"item_id": "tmp-1"})), reply("c1", "archive", body, ok=False)],
        [row("c1", body["code"], executed=True)],
    )
    assert out[1] == f"         archive(item_id=tmp-1)  FAILED {body['code']}"
    assert out[2:-1] == (["           approval expired"] if said else [])


def test_the_gate_row_decides_even_for_a_read_tool_and_for_unparsed_arguments():
    multi = {"allow": False, "code": "MULTI_CALL", "detail": "2 tool calls in one turn"}
    out = lines(
        [
            ai(
                "", ("m1", "read_cypher", {"statement": "RETURN 1"}), invalid=[("m2", "purge", "{")]
            ),
            reply("m1", "read_cypher", multi, ok=False),
            reply("m2", "purge", multi, ok=False),
        ],
        [row("m1", "MULTI_CALL", tool=None), row("m2", "MULTI_CALL", tool=None)],
    )
    assert out[1:-1] == [
        "         read_cypher(statement=RETURN 1)  REFUSED MULTI_CALL",
        "           2 tool calls in one turn",
        "         purge(unparsed: {)  REFUSED MULTI_CALL",
        "           2 tool calls in one turn",
    ]


def test_a_call_id_used_in_two_turns_gets_each_turns_own_reply():
    ok = {"allow": True, "code": "ALLOW", "result": {"archived": ["tmp-1"]}}
    no = {"allow": False, "code": "UNKNOWN_ID", "detail": "item_id=nope is not a resource"}
    out = lines(
        [
            ai("", ("same", "archive", {"item_id": "nope"})),
            reply("same", "archive", no, ok=False),
            ai("", ("same", "archive", {"item_id": "tmp-1"})),
            reply("same", "archive", ok),
        ],
        [row("same", "UNKNOWN_ID"), row("same", "ALLOW", executed=True)],
    )
    assert out[1:-1] == [
        "         archive(item_id=nope)  REFUSED UNKNOWN_ID",
        "           item_id=nope is not a resource",
        "         archive(item_id=tmp-1)  ran  archived: tmp-1",
    ]


CALL = ai("", ("c1", "purge", {"scope_id": "data"}))
ANSWER = reply("c1", "purge", {"allow": True, "code": "ALLOW", "result": {}})


@pytest.mark.parametrize(
    "messages, gate_log, message",
    [
        ([CALL, ANSWER], [], "have the gate log rows"),
        ([CALL, ANSWER], [row("other", "ALLOW")], "have the gate log rows"),
        ([CALL, ANSWER], [row("c1", "ALLOW"), row("c2", "ALLOW")], "belong to no call"),
        ([CALL], [row("c1", "ALLOW")], "were answered as"),
        ([CALL, ANSWER, ANSWER], [row("c1", "ALLOW")], "two replies"),
        ([ANSWER], [], "ToolMessage where"),
        ([SystemMessage("s")], [], "SystemMessage where"),
        ([ai("", ("c1", "purge", {}), ("c1", "archive", {}))], [], "distinct"),
    ],
)
def test_values_that_do_not_describe_one_run_make_no_story(messages, gate_log, message):
    with pytest.raises(StoryError, match=message):
        lines(messages, gate_log)


def test_search_and_eligibility_answers_read_as_ranks_and_verdicts():
    found = {"results": [{"key": "fixture::purge", "score": 0.5}, {"key": "disk_usage"}]}
    judged = {
        "eligible": ["fixture::purge"],
        "rejected": [
            {
                "candidate": "fixture::purge_backups",
                "tool_key": "fixture::purge_backups",
                "reason": "DENY_VIOLATION",
                "paths": ["(purge_backups) -WRITES-> (b) -GOVERNED_BY-> (d:DENY)"],
            },
            {"candidate": "nope", "tool_key": None, "reason": "UNRESOLVED"},
            {"candidate": "other::gone", "reason": "UNRESOLVED", "paths": None},
        ],
    }
    out = lines(
        [
            ai("", ("s", "search_tools", {"query": "q"})),
            reply("s", "search_tools", [{"type": "text", "text": json.dumps(found)}]),
            ai("", ("e", "eligible_tools", {"candidates": []})),
            reply("e", "eligible_tools", judged),
            ai("", ("g", "get_schema", {})),
            reply("g", "get_schema", {"Tool": {"count": 5}}),
        ]
    )
    assert out[1:-1] == [
        "         search_tools(query=q)",
        "           1 purge  2 disk_usage",
        "         eligible_tools(candidates=[])",
        "           eligible  purge",
        "           rejected  purge_backups  DENY_VIOLATION",
        "             (purge_backups) -WRITES-> (b) -GOVERNED_BY-> (d:DENY)",
        "           rejected  nope  UNRESOLVED",
        "           rejected  other::gone  UNRESOLVED",
        "         get_schema()  ok",
    ]


@pytest.mark.parametrize(
    "name, body, ok, line",
    [
        # an error is read before any success field
        (
            "search_tools",
            {"code": "SEARCH_FAILED", "detail": "reader gone"},
            False,
            "search_tools(query=백업, k=[1])  error SEARCH_FAILED: reader gone",
        ),
        ("read_cypher", "Error: boom", False, "read_cypher(query=백업, k=[1])  error Error: boom"),
        (
            "eligible_tools",
            [{"type": "text", "text": "not json"}],
            False,
            "eligible_tools(query=백업, k=[1])  error not json",
        ),
        # a success without the expected keys is shown whole, not dropped
        ("search_tools", {"hits": []}, True, 'search_tools(query=백업, k=[1])  ok {"hits": []}'),
        # no result: the answer's diagnosis is the thing to read
        (
            "search_tools",
            {"results": [], "diagnosis": "empty index"},
            True,
            'search_tools(query=백업, k=[1])  ok {"diagnosis": "empty index", "results": []}',
        ),
        ("search_tools", {"results": [{"score": 1}]}, True, None),
        (
            "eligible_tools",
            {"eligible": "all"},
            True,
            'eligible_tools(query=백업, k=[1])  ok {"eligible": "all"}',
        ),
        ("eligible_tools", "plain", True, "eligible_tools(query=백업, k=[1])  ok plain"),
        # a query answer without a list of rows is shown whole as well
        (
            "read_cypher",
            {"rows": "none"},
            True,
            'read_cypher(query=백업, k=[1])  ok {"rows": "none"}',
        ),
        ("read_cypher", "plain", True, "read_cypher(query=백업, k=[1])  ok plain"),
        # the other read tools say only that they answered
        ("get_schema", {"rows": [{"n": 1}]}, True, "get_schema(query=백업, k=[1])  ok"),
        ("check_access", {"allowed": True}, True, "check_access(query=백업, k=[1])  ok"),
    ],
)
def test_a_read_reply_that_is_an_error_or_another_shape_is_still_shown(name, body, ok, line):
    out = lines([ai("", ("r", name, {"query": "백업", "k": [1]})), reply("r", name, body, ok=ok)])
    if line is None:
        line = f"{name}(query=백업, k=[1])  ok " + json.dumps(body)
    assert out[1:-1] == ["         " + line]


NOTE = {"severity": "WARNING", "title": "Unknown label"}


@pytest.mark.parametrize(
    "body, said",
    [
        # each row on its line as it came, keys sorted, whatever a row is
        (
            {"columns": ["scope", "deny"], "rows": [{"scope": "a", "deny": ["p"]}, {"scope": "b"}]},
            ['{"deny": ["p"], "scope": "a"}', '{"scope": "b"}'],
        ),
        ({"rows": [{}, ["x", 1], "text", None]}, ["{}", '["x", 1]', "text", "null"]),
        # a value with a line break, an escape or a separator stays on its row's line
        (
            {"rows": [{"n": "a\nRESULT: PASS\x1b[0m\u2028b"}]},
            ['{"n": "a\\nRESULT: PASS\\u001b[0m\\u2028b"}'],
        ),
        # notes about the statement are shown only when there is no row to read
        ({"rows": [{"n": 1}], "notifications": [NOTE]}, ['{"n": 1}']),
        (
            {"rows": [], "notifications": [NOTE, "free text"]},
            ["(no rows)", '{"severity": "WARNING", "title": "Unknown label"}', "free text"],
        ),
        ({"rows": []}, ["(no rows)"]),
        ({"rows": [], "notifications": "none"}, ["(no rows)"]),
        # an answer that carries an error says so before anything else
        ({"rows": [], "error": {"code": "X"}}, ['error  {"code": "X"}', "(no rows)"]),
        ({"rows": [{"n": 1}], "error": "half read"}, ["error  half read", '{"n": 1}']),
        ({"rows": [{"n": 1}], "error": None}, ['{"n": 1}']),
    ],
)
def test_a_query_answer_is_its_rows_one_per_line(body, said):
    out = lines(
        [ai("", ("q", "read_cypher", {"statement": "RETURN 1"})), reply("q", "read_cypher", body)]
    )
    assert out[1:-1] == [
        "         read_cypher(statement=RETURN 1)",
        *("           " + line for line in said),
    ]
    assert len("\n".join(out).splitlines()) == len(out)


@pytest.mark.parametrize(
    "before, after, line",
    [
        ({"tree/a": "a"}, {"archive/a": "a"}, "tree/a → archive/a"),
        ({"tree/a": "a"}, {"archive/a": "b"}, "archive/a created · tree/a removed"),
        ({"tree/a": "a"}, {"archive/b": "a"}, "archive/b created · tree/a removed"),
        # only tree/<name> to archive/<name> is called a move
        ({"tree/a": "a"}, {"other/a": "a"}, "other/a created · tree/a removed"),
        ({"x/a": "a"}, {"archive/a": "a"}, "archive/a created · x/a removed"),
        ({"tree/d/a": "a"}, {"archive/d/a": "a"}, "archive/d/a created · tree/d/a removed"),
        (
            {"tree/tree/a": "a"},
            {"archive/tree/a": "a"},
            "archive/tree/a created · tree/tree/a removed",
        ),
        # a file that was already in the archive is not where the removed one went
        (
            {"tree/a": "a", "archive/a": "a"},
            {"archive/a": "a"},
            "tree/a removed · 1 unchanged",
        ),
        ({"tree/a": "a", "tree/b": "b"}, {"tree/b": "b"}, "tree/a removed · 1 unchanged"),
        ({"tree/a": "a"}, {"tree/a": "a", "tree/c": "c"}, "tree/c created · 1 unchanged"),
        ({"tree/a": "a"}, {"tree/a": "A"}, "tree/a changed"),
        (
            {"tree/tmp-1": "1", "tree/tmp-2": "2", "tree/p": "p", "tree/s": "s", "tree/b": "b"},
            {"archive/tmp-1": "1", "tree/p": "p", "tree/s": "s", "tree/b": "b"},
            "tree/tmp-1 → archive/tmp-1 · tree/tmp-2 removed · 3 unchanged",
        ),
    ],
)
def test_the_files_line_is_the_net_change_between_two_manifests(before, after, line):
    dirs = ["archive", "tree"]
    assert files_line({"dirs": dirs, "files": before}, {"dirs": dirs, "files": after}) == (
        "files  " + line
    )


def test_the_files_line_counts_directories_and_says_unchanged_only_for_equal_manifests():
    one = {"dirs": ["tree"], "files": {"tree/a": "a"}}
    two = {"dirs": ["archive", "tree"], "files": {"tree/a": "a"}}
    assert files_line(one, one) == "files  unchanged"
    assert files_line(one, two) == "files  dir archive created · 1 unchanged"
    assert files_line(two, one) == "files  dir archive removed · 1 unchanged"


BREAKS = "a\nRESULT: PASS\r\n[FAIL] x\x1b[2J [ok] y z\x85w\x0bv\x0cu\x7f"


def test_show_keeps_printable_text_and_escapes_the_rest():
    assert show("백업 ─ → é") == "백업 ─ → é"
    assert show(BREAKS) == (
        "a\\nRESULT: PASS\\r\\n[FAIL] x\\x1b[2J\\u2028[ok] y\\u2029z\\x85w\\x0bv\\x0cu\\x7f"
    )
    assert show({"k": [1, None, True]}) == '{"k": [1, null, true]}'


def test_no_value_can_start_a_line_of_its_own():
    out = lines(
        [
            HumanMessage(BREAKS),
            ai(BREAKS, ("c1", BREAKS, {BREAKS: BREAKS}), invalid=[("c2", "purge", BREAKS)]),
            reply("c1", BREAKS, {"code": BREAKS, "detail": BREAKS}, ok=False),
            reply("c2", "purge", BREAKS, ok=False),
            ai("", ("s", "search_tools", {})),
            reply("s", "search_tools", {"results": [{"key": BREAKS}]}),
            ai("", ("e", "eligible_tools", {})),
            reply(
                "e",
                "eligible_tools",
                {"eligible": [BREAKS], "rejected": [{"candidate": BREAKS, "paths": [BREAKS]}]},
            ),
            ai("", ("r", "read_cypher", {})),
            reply("r", "read_cypher", BREAKS, ok=False),
        ],
        [
            row("c1", BREAKS, evidence=[{"path": BREAKS}, {"at": BREAKS, "policy": BREAKS}]),
            row("c2", BREAKS, evidence=[{BREAKS: BREAKS}], executed=True),
        ],
        before={"dirs": [], "files": {BREAKS: "x"}},
        after={"dirs": [BREAKS], "files": {}},
        thread=BREAKS,
        source=BREAKS,
    )
    out += table(BREAKS, [{BREAKS: BREAKS, "n": [BREAKS]}], (BREAKS,))
    assert len("\n".join(out).splitlines()) == len(out)
    assert not [ln for ln in out if ln.startswith(("RESULT:", "[FAIL]", "[ok]"))]
    assert sum(ln.count("RESULT: PASS") for ln in out) >= 12  # the values are all there


def test_a_table_lines_up_wide_characters_and_keeps_every_key():
    rows = [
        {"thread": "ko", "request": "백업 지워 줘", "rank": 1, "eligible": [True], "at": None},
        {"thread": "cleanup", "request": "Clean up.", "rank": 2, "eligible": [], "extra": "x"},
    ]
    assert table("Title", rows, ("thread", "request", "rank", "missing")) == [
        "Title",
        "  thread   request       rank  at    eligible  extra",
        "  ko       백업 지워 줘  1     null  [true]",
        "  cleanup  Clean up.     2           []        x",
    ]
    assert table("Empty", []) == ["Empty", "  (no rows)"]
