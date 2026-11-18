"""Probe: a LangGraph agent loop over a real MCP tool, checkpointed to SQLite.

A StateGraph (model node -> ToolNode -> model node) whose model is a fake chat
model replaying fixed AIMessages, and whose tool is spikes/fixtures/sample_server.py's
``archive_files`` loaded through langchain-mcp-adapters (stdio). Checkpoints go
to an AsyncSqliteSaver; the file is then reopened with a fresh synchronous
SqliteSaver and the stored messages are compared with the live ones.

Checked by value: the tool-call arguments the model sent against what the
fixture handler reports it received; the ToolMessage name, tool_call_id,
content and status; a call with a missing argument coming back as a
ToolMessage with status "error" (not an exception); the reopened checkpoint,
compared as complete message dicts (``messages_to_dict``) with ids and
metadata populated on every scripted message, so a serializer that drops a
field fails.

Run: .venv/bin/python -I spikes/probe_langgraph.py <scratch-dir>
"""

from __future__ import annotations

import asyncio
import importlib.metadata as md
import json
import sqlite3
import sys
from pathlib import Path

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, messages_to_dict
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from preflight.paths import REPO

FAILURES: list[str] = []


def expect(label: str, actual, expected) -> None:
    ok = actual == expected
    print(f"[{'ok' if ok else 'FAIL'}] {label}: {json.dumps(actual, sort_keys=True, default=str)}")
    if not ok:
        print(f"       expected: {json.dumps(expected, sort_keys=True, default=str)}")
        FAILURES.append(label)


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


def build(model, tools, saver):
    async def call_model(state: MessagesState):
        return {"messages": [await model.ainvoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=saver)


def script(*messages: AIMessage) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter(messages))


async def run(db: Path) -> dict[str, list]:
    client = MultiServerMCPClient(
        {
            "fixture": {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-I", str(REPO / "spikes" / "fixtures" / "sample_server.py")],
            }
        }
    )
    tools = [t for t in await client.get_tools() if t.name == "archive_files"]
    expect("tools loaded", [t.name for t in tools], ["archive_files"])

    out = {}
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        good = script(
            AIMessage(
                id="ai-a1",
                content="",
                tool_calls=[
                    {"name": "archive_files", "args": {"item_id": "scratch-1"}, "id": "call_1"}
                ],
                response_metadata={"probe": "a1"},
                additional_kwargs={"probe_kw": 1},
            ),
            AIMessage(id="ai-a2", content="archived scratch-1", response_metadata={"probe": "a2"}),
        )
        app = build(good, tools, saver)
        state = await app.ainvoke(
            {"messages": [HumanMessage("archive the stale file scratch-1", id="human-a")]},
            {"configurable": {"thread_id": "A"}},
        )
        out["A"] = state["messages"]

        bad = script(
            AIMessage(
                id="ai-b1",
                content="",
                tool_calls=[{"name": "archive_files", "args": {}, "id": "call_2"}],
                response_metadata={"probe": "b1"},
            ),
            AIMessage(id="ai-b2", content="the call failed", response_metadata={"probe": "b2"}),
        )
        app = build(bad, tools, saver)
        state = await app.ainvoke(
            {"messages": [HumanMessage("archive something", id="human-b")]},
            {"configurable": {"thread_id": "B"}},
        )
        out["B"] = state["messages"]
    return out


def summarize(msgs) -> list[dict]:
    rows = []
    for m in msgs:
        row = {"type": m.type, "content": text_of(m.content)}
        if isinstance(m, AIMessage) and m.tool_calls:
            row["tool_calls"] = [{k: c[k] for k in ("name", "args", "id")} for c in m.tool_calls]
        if isinstance(m, ToolMessage):
            row.update(name=m.name, tool_call_id=m.tool_call_id, status=m.status)
        rows.append(row)
    return rows


def main(scratch: Path) -> None:
    scratch.mkdir(parents=True, exist_ok=True)
    db = scratch / "checkpoints.sqlite"
    db.unlink(missing_ok=True)
    live = asyncio.run(run(db))

    a = summarize(live["A"])
    expect("A message types", [r["type"] for r in a], ["human", "ai", "tool", "ai"])
    expect(
        "A tool call sent",
        a[1].get("tool_calls"),
        [{"name": "archive_files", "args": {"item_id": "scratch-1"}, "id": "call_1"}],
    )
    expect("A handler received", a[2]["content"], "received archive_files item_id=scratch-1")
    expect(
        "A ToolMessage fields",
        {k: a[2][k] for k in ("name", "tool_call_id", "status")},
        {"name": "archive_files", "tool_call_id": "call_1", "status": "success"},
    )
    expect("A final answer", a[3]["content"], "archived scratch-1")

    b = summarize(live["B"])
    expect("B message types", [r["type"] for r in b], ["human", "ai", "tool", "ai"])
    expect("B missing argument -> ToolMessage status", b[2]["status"], "error")
    print(f"     B error content: {b[2]['content'][:200]}")

    with SqliteSaver.from_conn_string(str(db)) as saver:
        for thread in ("A", "B"):
            stored = saver.get_tuple({"configurable": {"thread_id": thread}})
            reopened = messages_to_dict(stored.checkpoint["channel_values"]["messages"])
            expect(
                f"{thread} reopened checkpoint == live messages (full dicts)",
                reopened,
                messages_to_dict(live[thread]),
            )
            t = thread.lower()
            expect(
                f"{thread} scripted ids and metadata survive",
                [
                    (m["data"]["id"], m["data"].get("response_metadata"))
                    for m in reopened
                    if m["type"] != "tool"
                ],
                [
                    (f"human-{t}", {}),
                    (f"ai-{t}1", {"probe": f"{t}1"}),
                    (f"ai-{t}2", {"probe": f"{t}2"}),
                ],
            )
        history = list(saver.list({"configurable": {"thread_id": "A"}}))
        print(f"     thread A checkpoints stored: {len(history)}")
    with sqlite3.connect(db) as conn:
        tables = sorted(
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        )
    print(f"     sqlite tables: {tables}")

    versions = {
        p: md.version(p)
        for p in (
            "langgraph",
            "langgraph-checkpoint",
            "langgraph-checkpoint-sqlite",
            "aiosqlite",
            "langchain-core",
            "langchain-mcp-adapters",
            "mcp",
        )
    }
    print(f"     versions: {json.dumps(versions)}")
    print("RESULT:", "PASS" if not FAILURES else f"FAIL ({', '.join(FAILURES)})")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).resolve())
