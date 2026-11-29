"""The execution gate: tool level (toolgraph), then argument level (resource IDs in Relate).

``Gate.check(tool_key, args)`` returns a ``Verdict``. Checks run in this
order and the first failure is the verdict; every error, timeout or
unexpected answer refuses (fail closed):

1. tool level: toolgraph ``eligible_tools`` for the fixed principal under the
   ``strict`` profile, one candidate. The answer must echo the agent and
   profile (``QUERY_ERROR``), carry ``graph_state_verified: true``
   (``GRAPH_UNVERIFIED``; toolgraph 0.4.1 still returns eligibility after its
   retries fail and only sets this flag false), ``agent_found: true`` and list
   the key in ``eligible`` (``TOOL_NOT_ELIGIBLE``, with toolgraph's DENY paths
   as evidence when it rejected the key).
2. bindings: a tool with no entry in arg_bindings.yaml is ``MISSING_BINDING``.
   The arguments are deep-copied once here; every later step and the token
   use that copy, so the caller cannot change them while a read is pending.
3. arguments (``preflight/arguments.py``): ``TYPE_ERROR``, ``MISSING_ARG``,
   ``EXTRA_ARG``, ``ARRAY_ARG``, ``UNKNOWN_ID``, ``WRONG_KIND``.
4. graph, per bound param in name order, then a no-args tool's fixed target
   (always recursive) (``preflight/containment.py``): not
   fresh ``STALE_CONTAINMENT``; a DENY on the target or an ancestor
   ``DENY_ANCESTOR``; for a recursive param, a DENY below it
   ``DENY_DESCENDANT``. Evidence is ``[{"at": uri, "policy": id}]``, sorted.
5. any exception ``QUERY_ERROR``; no answer within ``timeout`` ``TIMEOUT``.

An allowed verdict carries a one-use approval token (``preflight/approval.py``)
and the toolgraph graph generation it was decided on. ``Gate.recheck`` asks
toolgraph again right before execution and refuses with ``GRAPH_CHANGED`` if
the generation moved or the tool is no longer eligible.

``split_turn`` handles the step before all of this: a model turn with more
than one tool call executes nothing, and every call in it gets ``MULTI_CALL``.
"""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

from preflight import approval
from preflight.arguments import check_arguments
from preflight.bindings import Bindings
from preflight.containment import (
    TARGET_STATEMENT,
    TargetFacts,
    interpret,
    target_params,
)
from preflight.resources import ResourceTable

CODES = (
    "ALLOW",
    "MULTI_CALL",
    "QUERY_ERROR",
    "TIMEOUT",
    "GRAPH_UNVERIFIED",
    "TOOL_NOT_ELIGIBLE",
    "MISSING_BINDING",
    "TYPE_ERROR",
    "MISSING_ARG",
    "EXTRA_ARG",
    "ARRAY_ARG",
    "UNKNOWN_ID",
    "WRONG_KIND",
    "STALE_CONTAINMENT",
    "DENY_ANCESTOR",
    "DENY_DESCENDANT",
    "GRAPH_CHANGED",
)
PRINCIPAL = "cleanup-agent"
PROFILE = "strict"
TIMEOUT_SECONDS = 2.0
_RESPONSE_KEYS = {"agent", "agent_found", "profile", "eligible", "rejected", "graph_state_verified"}


@dataclass(frozen=True)
class Verdict:
    allow: bool
    code: str
    detail: str = ""
    evidence: tuple[dict, ...] = ()
    token: str | None = field(default=None, repr=False)
    graph_generation: int | None = None
    #: The resource arguments the gate validated, ``{param, id}`` in parameter order, on an
    #: ALLOW and a containment refusal only. Not part of ``public()``: the gate log keeps it.
    targets: tuple[dict, ...] = ()

    def public(self) -> dict:
        """What the agent and the checkpoint may see: never the token."""
        return {
            "allow": self.allow,
            "code": self.code,
            "detail": self.detail,
            "evidence": list(self.evidence),
        }


def refuse(code: str, detail: str = "", evidence: Sequence[dict] = ()) -> Verdict:
    return Verdict(False, code, detail, tuple(evidence))


class ToolLevel(Protocol):
    async def eligible(self, agent: str, tool_key: str, profile: str) -> dict: ...


class GraphReader(Protocol):
    async def read(self, table: ResourceTable, resource_id: str) -> TargetFacts: ...


def _str_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _valid_rejected(rows: object) -> bool:
    if not isinstance(rows, list):
        return False
    for row in rows:
        if not isinstance(row, dict):
            return False
        if not isinstance(row.get("candidate"), str) or not isinstance(row.get("reason"), str):
            return False
        # an unresolved candidate (unknown or ambiguous) has tool_key None (selector.py:201)
        if not (row.get("tool_key") is None or isinstance(row.get("tool_key"), str)):
            return False
        if "paths" in row and not _str_list(row["paths"]):
            return False
    return True


def tool_level_verdict(resp: object, *, agent: str, profile: str, key: str) -> Verdict | int:
    """The graph generation if ``key`` is eligible, else a refusing Verdict."""
    try:
        return _tool_level_verdict(resp, agent=agent, profile=profile, key=key)
    except Exception as exc:  # noqa: BLE001 - an answer we cannot read refuses
        return refuse("QUERY_ERROR", f"unreadable eligible_tools answer: {type(exc).__name__}")


def _tool_level_verdict(resp: object, *, agent: str, profile: str, key: str) -> Verdict | int:
    if not isinstance(resp, dict) or not _RESPONSE_KEYS <= set(resp):
        return refuse("QUERY_ERROR", "eligible_tools answer is not the 0.4.1 contract")
    if resp["agent"] != agent or resp["profile"] != profile:
        return refuse("QUERY_ERROR", "eligible_tools answered for another agent or profile")
    if resp["graph_state_verified"] is not True:
        return refuse("GRAPH_UNVERIFIED", "toolgraph could not verify a stable graph state")
    generation = resp.get("graph_generation")
    if isinstance(generation, bool) or not isinstance(generation, int):
        return refuse("QUERY_ERROR", "eligible_tools answer has no graph generation")
    if resp["agent_found"] is not True:
        return refuse("TOOL_NOT_ELIGIBLE", f"agent {agent} is not in the graph")
    eligible, rejected = resp["eligible"], resp["rejected"]
    if not _str_list(eligible) or not _valid_rejected(rejected):
        return refuse("QUERY_ERROR", "eligible/rejected are not the 0.4.1 shapes")
    for row in rejected:
        if key in (row["tool_key"], row["candidate"]):
            return refuse(
                "TOOL_NOT_ELIGIBLE",
                f"toolgraph rejected {key}: {row['reason']}",
                [{"path": p} for p in row.get("paths", [])],
            )
    if eligible.count(key) != 1:
        return refuse("TOOL_NOT_ELIGIBLE", f"{key} is not in toolgraph's eligible list")
    return generation


def split_turn(tool_calls: Sequence[dict]) -> list[Verdict] | None:
    """``None`` for a turn with at most one call; else one MULTI_CALL refusal per call."""
    if len(tool_calls) <= 1:
        return None
    return [
        refuse("MULTI_CALL", f"{len(tool_calls)} tool calls in one turn; send one at a time")
        for _ in tool_calls
    ]


class Gate:
    def __init__(
        self,
        *,
        table: ResourceTable,
        bindings: Bindings,
        tool_level: ToolLevel,
        graph: GraphReader,
        key: bytes,
        principal: str = PRINCIPAL,
        profile: str = PROFILE,
        timeout: float = TIMEOUT_SECONDS,
        clock: Callable[[], float] | None = None,
    ):
        self.table = table
        self.bindings = bindings
        self.tool_level = tool_level
        self.graph = graph
        self.key = key
        self.principal = principal
        self.profile = profile
        self.timeout = timeout
        self.clock = clock
        unknown = sorted(t for t, rid in bindings.fixed.items() if rid not in table)
        if unknown:
            raise ValueError(f"no_args targets not in the resource table: {unknown}")

    async def _bounded(self, awaitable, what: str):
        try:
            return await asyncio.wait_for(awaitable, self.timeout), None
        except TimeoutError:
            return None, refuse("TIMEOUT", f"{what} did not answer within {self.timeout} s")
        except Exception as exc:  # noqa: BLE001 - every failure refuses
            return None, refuse("QUERY_ERROR", f"{what} failed: {type(exc).__name__}")

    async def _tool_level(self, tool_key: str) -> Verdict | int:
        resp, failed = await self._bounded(
            self.tool_level.eligible(self.principal, tool_key, self.profile), "eligible_tools"
        )
        if failed:
            return failed
        return tool_level_verdict(resp, agent=self.principal, profile=self.profile, key=tool_key)

    async def check(self, tool_key: str, args: object, *, preview: bool = False) -> Verdict:
        """Apply the execution policy. A preview rechecks ALLOW without issuing a token."""
        generation = await self._tool_level(tool_key)
        if isinstance(generation, Verdict):
            return generation
        spec = self.bindings.for_tool(tool_key)
        if spec is None:
            return refuse("MISSING_BINDING", f"{tool_key} has no entry in arg_bindings.yaml")
        try:
            args = copy.deepcopy(args)
        except Exception:  # noqa: BLE001
            return refuse("TYPE_ERROR", "arguments cannot be copied")
        problem = check_arguments({p: b.target_kind for p, b in spec.items()}, args, self.table)
        if problem:
            return refuse(*problem)
        validated = tuple({"param": param, "id": args[param]} for param in sorted(spec))
        targets = [(param, args[param], spec[param].recursive) for param in sorted(spec)]
        if tool_key in self.bindings.fixed:
            targets.append(("target", self.bindings.fixed[tool_key], True))
        for param, rid, recursive in targets:
            facts, failed = await self._bounded(self.graph.read(self.table, rid), "graph read")
            if failed:
                return failed
            if not isinstance(facts, TargetFacts):
                return refuse("QUERY_ERROR", "graph read returned no facts")
            if not facts.fresh:
                return refuse(
                    "STALE_CONTAINMENT",
                    "the graph's containment does not match the resource table; rerun the pipeline",
                )
            if facts.ancestors:
                return replace(
                    refuse(
                        "DENY_ANCESTOR", f"{param}={rid} is under a DENY policy", facts.ancestors
                    ),
                    targets=validated,
                )
            if recursive and facts.descendants:
                return replace(
                    refuse(
                        "DENY_DESCENDANT",
                        f"{param}={rid} contains resources under a DENY policy",
                        facts.descendants,
                    ),
                    targets=validated,
                )
        if preview:
            allowed = Verdict(True, "ALLOW", graph_generation=generation, targets=validated)
            return await self.recheck(tool_key, allowed)
        now = self.clock() if self.clock else None
        token = approval.issue(
            self.key,
            tool=tool_key,
            args=dict(args),
            table_digest=self.table.digest,
            graph_generation=generation,
            now=now,
        )
        return Verdict(True, "ALLOW", "", (), token, generation, validated)

    async def recheck(self, tool_key: str, verdict: Verdict) -> Verdict:
        """Right before execution: the same tool still eligible at the same generation."""
        generation = await self._tool_level(tool_key)
        if isinstance(generation, Verdict):
            return generation
        if generation != verdict.graph_generation:
            return refuse(
                "GRAPH_CHANGED",
                f"toolgraph generation moved from {verdict.graph_generation} to {generation}",
            )
        return verdict


class RelateGraphReader:
    """TARGET_STATEMENT over an async neo4j driver (writer Bolt, read transaction)."""

    def __init__(self, driver):
        self.driver = driver

    async def read(self, table: ResourceTable, resource_id: str) -> TargetFacts:
        params = target_params(table, resource_id)

        async def work(tx):
            result = await tx.run(TARGET_STATEMENT, params)
            return await result.data()

        async with self.driver.session() as session:
            records = await session.execute_read(work)
        return interpret(records, table, resource_id)


class ToolgraphToolLevel:
    """``eligible_tools`` through an MCP ClientSession to ``toolgraph serve``."""

    def __init__(self, session):
        self.session = session

    async def eligible(self, agent: str, tool_key: str, profile: str) -> dict:
        res = await self.session.call_tool(
            "eligible_tools", {"agent": agent, "candidates": [tool_key], "profile": profile}
        )
        if res.isError:
            raise RuntimeError("eligible_tools returned an error")
        if isinstance(res.structuredContent, dict):
            return res.structuredContent
        return json.loads(" ".join(getattr(c, "text", "") for c in res.content))
