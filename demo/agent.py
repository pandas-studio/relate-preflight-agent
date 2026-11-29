"""The LangGraph agent: a model node, a router, read tools, and one guarded node for fixture tools.

    agent -> route -> tools    (ToolNode: the six read tools only) -> agent
                   -> guarded  (gate + execution, for every other call)  -> agent
                   -> END      (a turn with no tool call)

``route`` sends a turn with more than one tool call (``turn_calls``: parsed
calls and calls whose arguments did not parse alike) to ``guarded`` whatever
the tools are; ``guarded`` then executes nothing and answers every call with
``MULTI_CALL`` (``preflight.gate.split_turn``). A single read-tool call goes to
the ``ToolNode``. Anything else (a fixture tool, or a name no server offers)
goes to ``guarded``, which refuses a call whose arguments did not parse with
``INVALID_CALL`` and a name no server offers with ``UNKNOWN_TOOL``. A turn whose
calls lack an id or share one raises ``UnanswerableTurn`` and the run stops.

``guarded`` maps the model's tool name to the qualified key
(``fixture::<name>``), asks the gate, rechecks the toolgraph generation, and
only then calls the fixture server through the one ``ClientSession`` with the
approval token in ``_meta``. The token never enters the state: the
checkpoint keeps the ToolMessage and a ``gate_log`` row with the code, the
evidence and the resource arguments the gate validated (``targets``). A
refusal, from the gate or the server, is a ToolMessage with
``status="error"`` whose JSON content carries ``code``, ``detail`` and
``evidence``, so the model can read why.
"""

from __future__ import annotations

import json
import operator
from collections.abc import Callable
from typing import Annotated

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from fixtures.server import SERVER_NAME, TOOLS
from preflight import approval
from preflight.gate import Verdict, refuse, split_turn

READ_TOOLS = (
    "read_cypher",
    "get_schema",
    "search_tools",
    "eligible_tools",
    "selection_explain",
    "check_access",
)
FIXTURE_TOOLS = tuple(TOOLS)

SYSTEM_PROMPT = """You clean up stale files for the platform team. You act as the agent \
cleanup-agent.

Tools:
- search_tools finds tools by what they do: give it the task in the user's words (Korean or \
English) as query, and the same task in the other language as translation (English for a \
Korean request, Korean for an English one), since tool descriptions use either language. It \
returns candidate tool keys, best first. A candidate is not a permission.
- get_schema and read_cypher read the policy graph in Relate (read-only). Every read needs a \
LIMIT.
- eligible_tools, selection_explain and check_access ask toolgraph whether cleanup-agent may \
use a tool (profile strict).
- list_stale, disk_usage, archive, purge and purge_backups act on files. They take resource \
IDs, never paths. Every call to them is checked by an execution gate first; a refusal comes \
back as an error with a code and evidence. Do not retry a refused call unchanged: pick an allowed \
alternative or ask a person.

Start every new request with search_tools, given the request in the user's words and its \
translation, before you read the graph or call a file tool. Send one tool call per turn."""


class AgentState(MessagesState):
    gate_log: Annotated[list[dict], operator.add]
    # The failure of the last guarded turn, for trace readers: tracegraph's LangGraph
    # adapter marks a step as failed where this channel first becomes truthy. The guarded
    # node sets it when a call is refused or fails, and the next agent turn clears it, so
    # each failed turn is its own error step. It holds a code and a tool name, never a token.
    error: str | None


class UnanswerableTurn(RuntimeError):
    """A turn whose calls cannot each get exactly one reply; the run stops, nothing runs."""


def turn_calls(message) -> list[dict]:
    """Every tool call in a turn: the parsed ones, then those whose arguments did not parse.

    LangChain keeps the second kind in ``invalid_tool_calls``; they count toward
    the one-call rule, so a malformed call next to a valid one stops both. Each
    call is answered under its own id, so a call without an id, or two calls
    sharing one, cannot be answered: that raises ``UnanswerableTurn`` before
    anything is routed (fail closed; no id is ever made up).
    """
    valid = list(getattr(message, "tool_calls", None) or [])
    invalid = [
        {"id": c.get("id"), "name": c.get("name"), "args": c.get("args"), "invalid": True}
        for c in getattr(message, "invalid_tool_calls", None) or []
    ]
    calls = valid + invalid
    ids = [c["id"] for c in calls]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise UnanswerableTurn(f"tool call ids must be present and distinct, got {ids!r}")
    return calls


def route(state: AgentState) -> str:
    calls = turn_calls(state["messages"][-1])
    if not calls:
        return END
    if len(calls) == 1 and not calls[0].get("invalid") and calls[0]["name"] in READ_TOOLS:
        return "tools"
    return "guarded"


def _tool_message(call: dict, body: dict, *, ok: bool) -> ToolMessage:
    return ToolMessage(
        content=json.dumps(body, sort_keys=True),
        tool_call_id=call["id"],
        name=call["name"],
        status="success" if ok else "error",
    )


def _refusal(call: dict, verdict: Verdict) -> ToolMessage:
    return _tool_message(call, verdict.public(), ok=False)


def _log_row(
    call: dict, key: str | None, code: str, evidence=(), executed=False, targets=()
) -> dict:
    return {
        "tool_call_id": call["id"],
        "tool": key,
        "args": call.get("args"),
        "code": code,
        "evidence": list(evidence),
        "executed": executed,
        "targets": list(targets),
    }


class Guarded:
    """The guarded node. ``on_token`` sees each issued token (tests check none is stored)."""

    def __init__(self, gate, fixture_session, on_token: Callable[[str], None] | None = None):
        self.gate = gate
        self.session = fixture_session
        self.on_token = on_token

    async def __call__(self, state: AgentState) -> dict:
        calls = turn_calls(state["messages"][-1])
        multi = split_turn(calls)
        if multi is not None:
            return {
                "messages": [_refusal(c, v) for c, v in zip(calls, multi, strict=True)],
                "gate_log": [_log_row(c, None, v.code) for c, v in zip(calls, multi, strict=True)],
                "error": "MULTI_CALL",
            }
        call = calls[0]
        message, row = await self._one(call)
        out = {"messages": [message], "gate_log": [row]}
        if row["code"] != "ALLOW":
            out["error"] = f"{row['code']} {call['name']}"
        return out

    async def _one(self, call: dict) -> tuple[ToolMessage, dict]:
        name = call["name"]
        if call.get("invalid"):
            verdict = refuse("INVALID_CALL", f"the arguments of {name!r} could not be parsed")
            return _refusal(call, verdict), _log_row(call, None, verdict.code)
        if name not in FIXTURE_TOOLS:
            verdict = refuse("UNKNOWN_TOOL", f"no tool named {name!r} is offered")
            return _refusal(call, verdict), _log_row(call, None, verdict.code)
        key = f"{SERVER_NAME}::{name}"
        verdict = await self.gate.check(key, call["args"])
        if verdict.allow:
            verdict = await self.gate.recheck(key, verdict)
        if not verdict.allow:
            row = _log_row(call, key, verdict.code, verdict.evidence, targets=verdict.targets)
            return _refusal(call, verdict), row
        if self.on_token is not None:
            self.on_token(verdict.token)
        result = await self.session.call_tool(
            name, call["args"], meta={approval.META_KEY: verdict.token}
        )
        text = "".join(getattr(c, "text", "") for c in result.content)
        if result.isError:
            try:
                body = json.loads(text)
                code, detail = body["code"], body["detail"]
            except (ValueError, KeyError, TypeError):
                code, detail = "SERVER_ERROR", text[:500]
            body = {"allow": False, "code": code, "detail": detail, "evidence": []}
            row = _log_row(call, key, code, executed=True, targets=verdict.targets)
            return _tool_message(call, body, ok=False), row
        body = {"allow": True, "code": "ALLOW", "result": result.structuredContent}
        row = _log_row(call, key, "ALLOW", executed=True, targets=verdict.targets)
        return _tool_message(call, body, ok=True), row


def build_graph(model, read_tools, guarded: Guarded, checkpointer, system_prompt=SYSTEM_PROMPT):
    names = sorted(t.name for t in read_tools)
    if names != sorted(READ_TOOLS):
        raise ValueError(f"read tools must be exactly {sorted(READ_TOOLS)}, got {names}")

    async def agent(state: AgentState) -> dict:
        reply = await model.ainvoke([SystemMessage(system_prompt), *state["messages"]])
        if not isinstance(reply, AIMessage):
            raise TypeError(f"the model returned {type(reply).__name__}, not an AIMessage")
        if state.get("error"):
            return {"messages": [reply], "error": None}
        return {"messages": [reply]}

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(read_tools))
    graph.add_node("guarded", guarded)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", "guarded": "guarded", END: END})
    graph.add_edge("tools", "agent")
    graph.add_edge("guarded", "agent")
    return graph.compile(checkpointer=checkpointer)
