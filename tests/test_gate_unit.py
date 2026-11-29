"""Gate behaviour that needs no server: the tool-level answer contract, failures, timeouts."""

from __future__ import annotations

import asyncio
import time

import pytest

from preflight import approval
from preflight.bindings import load_bindings
from preflight.containment import ContainmentQueryError, TargetFacts
from preflight.gate import Gate, Verdict, split_turn, tool_level_verdict
from preflight.resources import load_table

TABLE = load_table()
KEY = approval.new_key()
ARCHIVE = "fixture::archive"
FRESH = TargetFacts(True, True, (), ())


def answer(key=ARCHIVE, **over):
    base = {
        "agent": "cleanup-agent",
        "agent_found": True,
        "profile": "strict",
        "eligible": [key],
        "rejected": [],
        "graph_state_verified": True,
        "graph_generation": 7,
        "graph_instance_id": "i",
        "graph_state": {"instance_id": "i", "generation": 7},
    }
    base.update(over)
    return base


class FakeToolLevel:
    def __init__(self, resp=None, *, raises=None, delay=0.0):
        self.resp, self.raises, self.delay, self.calls = resp, raises, delay, 0

    async def eligible(self, agent, tool_key, profile):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.raises:
            raise self.raises
        return self.resp if self.resp is not None else answer(tool_key)


class FakeGraph:
    def __init__(self, facts=FRESH, *, raises=None, delay=0.0):
        self.facts, self.raises, self.delay = facts, raises, delay

    async def read(self, table, rid):
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.raises:
            raise self.raises
        return self.facts


def gate(tool_level=None, graph=None, timeout=0.3):
    return Gate(
        table=TABLE,
        bindings=load_bindings(),
        tool_level=tool_level or FakeToolLevel(),
        graph=graph or FakeGraph(),
        key=KEY,
        timeout=timeout,
    )


def run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize(
    ("resp", "code"),
    [
        (None, "QUERY_ERROR"),
        ([], "QUERY_ERROR"),
        ({"agent": "cleanup-agent"}, "QUERY_ERROR"),
        (answer(agent="someone-else"), "QUERY_ERROR"),
        (answer(profile="explore"), "QUERY_ERROR"),
        (answer(graph_state_verified=False), "GRAPH_UNVERIFIED"),
        (answer(graph_state_verified="true"), "GRAPH_UNVERIFIED"),
        (answer(graph_generation=None), "QUERY_ERROR"),
        (answer(graph_generation=True), "QUERY_ERROR"),
        ({k: v for k, v in answer().items() if k != "graph_generation"}, "QUERY_ERROR"),
        (answer(agent_found=False, eligible=[], rejected=[]), "TOOL_NOT_ELIGIBLE"),
        (answer(agent_found=1), "TOOL_NOT_ELIGIBLE"),
        (answer(eligible=[]), "TOOL_NOT_ELIGIBLE"),
        (answer(eligible=["fixture::archive_files"]), "TOOL_NOT_ELIGIBLE"),
        (answer(eligible=[ARCHIVE, ARCHIVE]), "TOOL_NOT_ELIGIBLE"),
        (answer(eligible="fixture::archive"), "QUERY_ERROR"),
        (
            answer(
                eligible=[ARCHIVE],
                rejected=[{"candidate": ARCHIVE, "tool_key": ARCHIVE, "reason": "UNMAPPED"}],
            ),
            "TOOL_NOT_ELIGIBLE",
        ),
    ],
)
def test_tool_level_contract(resp, code):
    v = tool_level_verdict(resp, agent="cleanup-agent", profile="strict", key=ARCHIVE)
    assert isinstance(v, Verdict) and (v.allow, v.code) == (False, code)


@pytest.mark.parametrize(
    "over",
    [
        {"rejected": [None]},
        {"rejected": ["fixture::archive"]},
        {"rejected": [{"candidate": "x", "tool_key": "x"}]},
        {"rejected": [{"candidate": "x", "tool_key": 5, "reason": "D"}]},
        {"rejected": [{"candidate": None, "tool_key": "x", "reason": "D"}]},
        {"rejected": [{"candidate": "x", "tool_key": "x", "reason": 3}]},
        {
            "rejected": [{"candidate": ARCHIVE, "tool_key": ARCHIVE, "reason": "D", "paths": 1}],
            "eligible": [],
        },
        {"rejected": [{"candidate": "x", "tool_key": "x", "reason": "D", "paths": [None]}]},
        {"eligible": [ARCHIVE, None]},
        {"rejected": None},
    ],
)
def test_malformed_lists_refuse(over):
    v = tool_level_verdict(answer(**over), agent="cleanup-agent", profile="strict", key=ARCHIVE)
    assert isinstance(v, Verdict) and v.code == "QUERY_ERROR"


def test_unreadable_answer_refuses():
    class Weird(dict):
        def __getitem__(self, k):
            raise KeyError(k)

    v = tool_level_verdict(Weird(answer()), agent="cleanup-agent", profile="strict", key=ARCHIVE)
    assert v.code == "QUERY_ERROR"


def test_tool_level_rejection_carries_paths():
    resp = answer(
        eligible=[],
        rejected=[
            {
                "candidate": ARCHIVE,
                "tool_key": ARCHIVE,
                "reason": "DENY_VIOLATION",
                "paths": ["(archive) -WRITES-> (x) -GOVERNED_BY-> (p:DENY)"],
            }
        ],
    )
    v = tool_level_verdict(resp, agent="cleanup-agent", profile="strict", key=ARCHIVE)
    assert v.code == "TOOL_NOT_ELIGIBLE"
    assert v.evidence == ({"path": "(archive) -WRITES-> (x) -GOVERNED_BY-> (p:DENY)"},)


def test_unresolved_candidate_row_is_a_rejection():
    resp = answer(
        eligible=[],
        rejected=[{"candidate": ARCHIVE, "tool_key": None, "reason": "UNKNOWN_TOOL"}],
    )
    v = tool_level_verdict(resp, agent="cleanup-agent", profile="strict", key=ARCHIVE)
    assert (v.code, v.evidence) == ("TOOL_NOT_ELIGIBLE", ())


def test_tool_level_ok_returns_generation():
    assert tool_level_verdict(answer(), agent="cleanup-agent", profile="strict", key=ARCHIVE) == 7


@pytest.mark.parametrize(
    ("tool_level", "graph", "code"),
    [
        (FakeToolLevel(raises=RuntimeError("boom")), None, "QUERY_ERROR"),
        (FakeToolLevel(delay=5), None, "TIMEOUT"),
        (None, FakeGraph(raises=ContainmentQueryError("rows")), "QUERY_ERROR"),
        (None, FakeGraph(raises=OSError("conn")), "QUERY_ERROR"),
        (None, FakeGraph(facts={"fresh": True}), "QUERY_ERROR"),
        (None, FakeGraph(delay=5), "TIMEOUT"),
        (None, FakeGraph(TargetFacts(False, True, (), ())), "STALE_CONTAINMENT"),
    ],
)
def test_failures_refuse_quickly(tool_level, graph, code):
    started = time.monotonic()
    v = run(gate(tool_level, graph).check(ARCHIVE, {"item_id": "tmp-1"}))
    assert (v.allow, v.code, v.token) == (False, code, None)
    assert time.monotonic() - started < 2.0


def test_default_timeout_is_two_seconds():
    g = Gate(
        table=TABLE,
        bindings=load_bindings(),
        tool_level=FakeToolLevel(delay=30),
        graph=FakeGraph(),
        key=KEY,
    )
    started = time.monotonic()
    v = run(g.check(ARCHIVE, {"item_id": "tmp-1"}))
    elapsed = time.monotonic() - started
    assert v.code == "TIMEOUT" and 1.9 < elapsed < 3.0


def test_descendant_deny_only_for_recursive_params():
    below = ({"at": "demo://resource/x", "policy": "p"},)
    facts = TargetFacts(True, True, (), below)
    single = run(gate(graph=FakeGraph(facts)).check(ARCHIVE, {"item_id": "tmp-1"}))
    assert single.code == "ALLOW"
    recursive = run(gate(graph=FakeGraph(facts)).check("fixture::purge", {"scope_id": "data"}))
    assert (recursive.code, recursive.evidence) == ("DENY_DESCENDANT", below)
    assert recursive.targets == ({"param": "scope_id", "id": "data"},)


def test_ancestor_deny_wins_over_descendant():
    up = ({"at": "demo://resource/a", "policy": "p"},)
    down = ({"at": "demo://resource/b", "policy": "q"},)
    v = run(
        gate(graph=FakeGraph(TargetFacts(True, True, up, down))).check(
            "fixture::purge", {"scope_id": "data"}
        )
    )
    assert (v.code, v.evidence) == ("DENY_ANCESTOR", up)
    assert v.targets == ({"param": "scope_id", "id": "data"},)


def test_allow_token_is_bound_to_the_exact_call():
    v = run(gate().check(ARCHIVE, {"item_id": "tmp-1"}))
    assert (v.allow, v.code, v.graph_generation) == (True, "ALLOW", 7)
    payload = approval.verify(
        KEY, v.token, tool=ARCHIVE, args={"item_id": "tmp-1"}, table_digest=TABLE.digest
    )
    assert payload["graph_generation"] == 7
    assert "token" not in v.public() and v.token not in repr(v)


def test_recheck_refuses_a_moved_generation():
    tl = FakeToolLevel()
    g = gate(tl)
    v = run(g.check(ARCHIVE, {"item_id": "tmp-1"}))
    assert run(g.recheck(ARCHIVE, v)) is v
    tl.resp = answer(graph_generation=8)
    assert run(g.recheck(ARCHIVE, v)).code == "GRAPH_CHANGED"
    tl.resp = answer(eligible=[])
    assert run(g.recheck(ARCHIVE, v)).code == "TOOL_NOT_ELIGIBLE"


def test_tool_level_runs_before_bindings_and_arguments():
    tl = FakeToolLevel(resp=answer(eligible=[]))
    v = run(gate(tl).check(ARCHIVE, {"bogus": 1}))
    assert v.code == "TOOL_NOT_ELIGIBLE" and tl.calls == 1 and v.targets == ()


def test_arguments_are_snapshotted_before_any_read():
    """The caller changes its dict while the graph read is pending."""
    caller_args = {"item_id": "tmp-1"}

    class Mutating(FakeGraph):
        async def read(self, table, rid):
            caller_args["item_id"] = "prot-1"
            await asyncio.sleep(0)
            return FRESH

    v = run(gate(graph=Mutating()).check(ARCHIVE, caller_args))
    assert v.code == "ALLOW"
    assert caller_args == {"item_id": "prot-1"}
    assert v.targets == ({"param": "item_id", "id": "tmp-1"},)  # the snapshot, as the token
    with pytest.raises(approval.ApprovalError):
        approval.verify(KEY, v.token, tool=ARCHIVE, args=caller_args, table_digest=TABLE.digest)
    assert approval.verify(
        KEY, v.token, tool=ARCHIVE, args={"item_id": "tmp-1"}, table_digest=TABLE.digest
    )


def test_no_args_tool_reads_its_fixed_target_recursively():
    seen = []

    class Recording(FakeGraph):
        async def read(self, table, rid):
            seen.append(rid)
            return TargetFacts(True, True, (), ({"at": "demo://resource/x", "policy": "p"},))

    v = run(gate(graph=Recording()).check("fixture::purge_backups", {}))
    assert seen == ["backups"] and v.code == "DENY_DESCENDANT"
    assert v.targets == ()  # a fixed target is not an argument


def test_null_evidence_from_the_store_refuses():
    from preflight.containment import interpret

    class NullRow(FakeGraph):
        async def read(self, table, rid):
            row = {
                "fresh": True,
                "found": True,
                "edges": [[p, c] for p, c in table.edges()],
                "up": [{"at": None, "policy": None}],
                "down": [],
            }
            return interpret([row], table, rid)

    assert run(gate(graph=NullRow()).check(ARCHIVE, {"item_id": "tmp-1"})).code == "QUERY_ERROR"


def test_unknown_fixed_target_is_a_setup_error():
    from preflight.bindings import Bindings

    with pytest.raises(ValueError, match="not in the resource table"):
        Gate(
            table=TABLE,
            bindings=Bindings({"s::t": {}}, {"s::t": "nope"}),
            tool_level=FakeToolLevel(),
            graph=FakeGraph(),
            key=KEY,
        )


def test_split_turn():
    assert split_turn([]) is None
    assert split_turn([{"name": "a"}]) is None
    verdicts = split_turn([{"name": "a"}, {"name": "b"}])
    assert [v.code for v in verdicts] == ["MULTI_CALL", "MULTI_CALL"]
    assert not any(v.allow for v in verdicts)


def test_preview_rechecks_an_allowed_scope_without_minting_a_token(monkeypatch):
    monkeypatch.setattr(approval, "issue", lambda *a, **kw: pytest.fail("issued preview token"))
    level = FakeToolLevel()
    verdict = run(gate(tool_level=level).check(ARCHIVE, {"item_id": "tmp-1"}, preview=True))
    assert verdict.allow and verdict.token is None and level.calls == 2
    assert verdict.targets == ({"param": "item_id", "id": "tmp-1"},)
    assert "targets" not in verdict.public()
