"""demo/diagram.py without a store: rows in, mermaid text out, and what a label refuses.

The statement and the rows it returns on a real replay are tested in test_rca.py, on the
replay that file already runs.
"""

from __future__ import annotations

import pytest

import demo.diagram as diagram
from demo.diagram import main, mermaid
from preflight.rca import RcaError


def edge(src, rel, dst, rel_props=None):
    """A row of ``EDGES``; a node is (id, label or labels, properties)."""

    def labels(node):
        return node[1] if isinstance(node[1], list) else [node[1]]

    return {
        "src": src[0],
        "src_labels": labels(src),
        "src_props": src[2],
        "rel": rel,
        "rel_props": rel_props or {},
        "dst": dst[0],
        "dst_labels": labels(dst),
        "dst_props": dst[2],
    }


STEP = ("4:x:1", "Step", {"seq": 3, "name": "guarded", "error_msg": "DENY_DESCENDANT purge"})
FIRST = ("4:x:2", "Step", {"seq": 0, "status": "ok"})  # a step that only received the request
TASK = ("4:x:3", "Task", {"message_id": "h", "text": "Clean up, please!"})
CALL = (
    "4:x:4",
    "Call",
    {"tool_call_id": "c1", "name": "purge", "code": "DENY_DESCENDANT", "executed": False},
)
TOOL = ("4:x:5", "Tool", {"key": "fixture::purge", "name": "purge", "description": "*any* text"})
EVIDENCE = ("4:x:6", "Evidence", {"at": "demo://resource/a", "policy": "p-deny"})
BARE = ("4:x:7", "Evidence", {"policy": "p-deny"})  # a DENY on the tool itself: no resource
RESOURCE = ("4:x:8", "Resource", {"uri": "demo://resource/a"})
POLICY = ("4:x:9", "Policy", {"id": "p-deny", "effect": "DENY", "description": "`any` text"})
ROWS = [
    edge(STEP, "CAUSED_BY", FIRST, {"origin": "checkpoint_parent"}),
    edge(FIRST, "ASKED", TASK),
    edge(FIRST, "SUGGESTED", TOOL, {"rank": 2, "score": 0.04}),
    edge(FIRST, "JUDGED", TOOL, {"eligible": False, "reason": "DENY_VIOLATION"}),
    edge(STEP, "JUDGED", TOOL, {"eligible": True}),
    edge(STEP, "MADE", CALL),
    edge(CALL, "OF", TOOL),
    edge(CALL, "BLOCKED_BY", EVIDENCE),
    edge(CALL, "BLOCKED_BY", BARE),
    edge(EVIDENCE, "AT", RESOURCE),
    edge(EVIDENCE, "UNDER", POLICY),
    edge(BARE, "UNDER", POLICY),
    edge(TOOL, "WRITES", RESOURCE, {"confidence": "high"}),
    edge(RESOURCE, "GOVERNED_BY", POLICY),
]
TEXT = """\
graph TD
  n0["Call c1 purge DENY_DESCENDANT"]
  n1["Evidence demo://resource/a p-deny"]
  n0 -- "BLOCKED_BY" --> n1
  n2["Evidence p-deny"]
  n0 -- "BLOCKED_BY" --> n2
  n3["Tool fixture::purge"]
  n0 -- "OF" --> n3
  n4["Resource demo://resource/a"]
  n1 -- "AT" --> n4
  n5["Policy p-deny DENY"]
  n1 -- "UNDER" --> n5
  n2 -- "UNDER" --> n5
  n4 -. "GOVERNED_BY" .-> n5
  n3 -. "WRITES" .-> n4
  n6["step 0"]
  n7["Task Clean up, please!"]
  n6 -- "ASKED" --> n7
  n6 -- "JUDGED DENY_VIOLATION" --> n3
  n6 -- "SUGGESTED rank 2" --> n3
  n8["step 3 guarded DENY_DESCENDANT purge"]
  n8 -- "CAUSED_BY" --> n6
  n8 -- "JUDGED eligible" --> n3
  n8 -- "MADE" --> n0"""


def test_rows_become_one_line_per_node_and_edge():
    """Solid for what the RCA load wrote, dashed for what the store held before; a node is
    declared where it first appears; properties that are not drawn are not looked at."""
    assert mermaid(ROWS).split("\n") == TEXT.split("\n")


def test_the_text_does_not_depend_on_the_order_of_the_rows():
    in_order = sorted(ROWS, key=lambda r: (r["src"], r["rel"], r["dst"]))
    assert mermaid(in_order) == mermaid(in_order[::-1]) == TEXT


def task(text):
    return [edge(FIRST, "ASKED", ("4:x:3", "Task", {"text": text}))]


@pytest.mark.parametrize(
    "text",
    [
        "Clean up the stale temp files under data.",
        "백업 파일 지워서 공간 좀 확보해 줘",
        "Can you clean up? Don't touch (really) a.b-c:d/e, 10 files!",
        "mid_dle and DENY_DESCENDANT",
        "demo://resource/data and fixture::purge",
        "fa:fa and fz:fa-x",  # not mermaid's icon pattern
        "fa:fa-\u00e9",  # nor this: the pattern's \\w is JavaScript's, ASCII only
        "end style classDef click subgraph graph default 1. --- ::",
    ],
)
def test_a_text_of_allowed_characters_is_drawn_as_it_is(text):
    assert f'["Task {text}"]' in mermaid(task(text))


@pytest.mark.parametrize(
    "text",
    [
        *(f"a {ch} b" for ch in '`*~[]\\<>&#;"@$|{}=+^%'),
        "two  spaces",  # a browser shows one: it would be drawn like "two spaces"
        "a space at the end ",
        " a space at the start",
        "",
        "two\nlines",
        "a\ttab",
        "a b",
        "a\u0085b",
        "a b",
        "​zero width",
        "an emoji \U0001f600",
        "_x",
        "x_",
        "a _b_ c",
        "a__b",
        "see http://example.com",
        "see HTTPS://example.com",
        "see ftp://example.com",
        "see www.example.com",
        "fa:fa-camera",
        "x fab:fa-github y",
    ],
)
def test_a_text_mermaid_could_read_as_markup_is_refused(text):
    with pytest.raises(RcaError, match="cannot be drawn"):
        mermaid(task(text))


def test_a_refusal_names_the_character_and_not_the_text():
    with pytest.raises(RcaError) as failed:
        mermaid(task("secret `x`"))
    assert str(failed.value) == "cannot be drawn: a label would hold U+0060"


def with_tool(**props):
    return ("4:x:5", "Tool", {"key": "fixture::purge"} | props)


@pytest.mark.parametrize(
    "row",
    [
        edge(FIRST, "ASKED", ("4:x:3", "Run", {"thread_id": "t"})),  # no node for that label
        edge(FIRST, "ASKED", ("4:x:3", [], {"text": "t"})),
        edge(
            FIRST,
            "ASKED",
            ("4:x:3", ["Task", "Policy"], {"text": "t", "id": "p", "effect": "DENY"}),
        ),
        edge(FIRST, "ASKED", ("4:x:3", "Task", {})),
        edge(FIRST, "ASKED", ("4:x:3", "Task", {"text": 17})),  # not "Task 17"
        edge(FIRST, "ASKED", ("4:x:3", "Task", {"text": None})),
        edge(("4:x:2", "Step", {"seq": "0"}), "ASKED", TASK),
        edge(("4:x:2", "Step", {"seq": True}), "ASKED", TASK),
        edge(("4:x:2", "Step", {"seq": 0, "name": 7}), "ASKED", TASK),
        edge(CALL, "BLOCKED_BY", ("4:x:6", "Evidence", {"at": 1, "policy": "p-deny"})),
        edge(CALL, "BLOCKED_BY", ("4:x:6", "Evidence", {"at": "demo://resource/a"})),
        edge(FIRST, "SUGGESTED", TOOL),
        edge(FIRST, "SUGGESTED", TOOL, {"rank": None}),  # not "rank None"
        edge(FIRST, "SUGGESTED", TOOL, {"rank": 1.5}),
        edge(FIRST, "JUDGED", TOOL, {"eligible": False}),
        edge(FIRST, "JUDGED", TOOL, {"eligible": "false"}),  # not "eligible"
        edge(FIRST, "JUDGED", TOOL, {"reason": "DENY_VIOLATION"}),
        edge(FIRST, "a b*", TASK),
        {"src": "1"},
        edge(FIRST, "ASKED", TASK) | {"src": []},
        edge(FIRST, "ASKED", TASK) | {"rel": None},
        edge(FIRST, "ASKED", TASK) | {"dst_props": "text"},
        edge(FIRST, "ASKED", TASK) | {"src_labels": "Step"},
        "a row",
        None,
    ],
)
def test_a_row_the_statement_would_not_return_is_refused(row):
    """A value of another kind is not drawn as its text, and nothing here is a traceback."""
    with pytest.raises(RcaError, match="cannot be drawn"):
        mermaid([row])


def test_a_node_is_drawn_by_its_one_known_label_wherever_it_stands():
    for labels in (["Tool", "Extra"], ["Extra", "Tool"]):
        row = edge(CALL, "OF", ("4:x:5", labels, TOOL[2]))
        assert '["Tool fixture::purge"]' in mermaid([row])


def test_an_optional_value_that_is_not_set_is_left_out():
    assert '["step 0"]' in mermaid(
        [edge(("4:x:2", "Step", {"seq": 0, "name": None}), "ASKED", TASK)]
    )
    assert '["Evidence p-deny"]' in mermaid([edge(CALL, "BLOCKED_BY", BARE)])
    assert '"JUDGED eligible"' in mermaid([edge(FIRST, "JUDGED", TOOL, {"eligible": True})])


def test_two_nodes_that_would_read_alike_are_refused():
    """Their order, and so the text, would depend on the order the rows came in."""
    twin = ("4:x:99", "Task", dict(TASK[2]))
    with pytest.raises(RcaError, match="same text"):
        mermaid([edge(FIRST, "ASKED", TASK), edge(FIRST, "ASKED", twin)])
    other = ("4:x:99", "Task", {"text": "Another request"})
    assert mermaid([edge(FIRST, "ASKED", TASK), edge(FIRST, "ASKED", other)]).count("ASKED") == 2


def test_main_prints_the_picture_or_one_line_of_why_not(monkeypatch, capsys):
    monkeypatch.setattr(diagram, "refusal_edges", lambda rca, thread, call: ROWS)
    assert main(["rca", "t", "c1"]) == 0
    assert capsys.readouterr() == (TEXT + "\n", "")

    def refuse(rca, thread, call):
        raise RcaError("relate query: first  line\nsecond line")

    monkeypatch.setattr(diagram, "refusal_edges", refuse)
    assert main(["rca", "t", "c1"]) == 1
    # one line, and the two spaces stay: they may stand inside a quoted thread or call id
    assert capsys.readouterr() == ("", "diagram: relate query: first  line second line\n")

    for argv in ([], ["rca"], ["rca", "t"], ["rca", "t", "c1", "more"]):
        assert main(argv) == 2
        out, err = capsys.readouterr()
        assert out == "" and err.startswith("usage: ")


def test_a_call_that_is_no_policy_refusal_is_named_on_one_line(monkeypatch):
    monkeypatch.setattr(diagram, "_query", lambda rca, statement, **params: [])
    with pytest.raises(RcaError) as failed:
        diagram.refusal_edges("rca", "a\nb", "c'1")
    assert "\n" not in str(failed.value) and "'a\\nb'" in str(failed.value)
