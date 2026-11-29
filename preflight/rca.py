"""Root-cause analysis in one Relate store: a run's causal trace next to its policy graph.

``build(workdir)`` reads the run's LangGraph checkpoints (``<workdir>/checkpoints.sqlite``),
has tracegraph turn each thread into a causal graph, and writes those graphs into a clone
of the run's store (``<workdir>/rca``), linked to the tools, resources and policies already
there. ``QUERIES`` then answer, in one statement each, which calls the gate refused and what
blocked them, which request each policy refusal served, and how often each policy refused.

What a step did is read from the checkpoints, never guessed: tracegraph's step ids are the
checkpoint ids, a thread must be one chain of checkpoints, each checkpoint's messages and
gate log must extend its parent's, and its tool results and gate-log rows must answer the
calls of the turn before it one to one (``attribute``). Every reference the load would make
is checked against the clone it is written to, and anything that matches nothing stops the
build: a tool, a causal edge's endpoint, a refusal's evidence (``link_evidence``). Evidence
is linked by match, not by parsing: a ``DENY_*`` ``{at, policy}`` only when that resource is
``GOVERNED_BY`` that DENY policy, a ``TOOL_NOT_ELIGIBLE`` path only when it equals a path
toolgraph 0.4.1 would render from this store (``deny_paths``). Measured in
spikes/results/rca.txt (probe_rca.py).

The run's store and ``demo/store.rl`` are never written, and the checkpoints are read from a
private copy (``snapshot``); the clone is made after the run's servers and checkpointer have
closed.
"""

from __future__ import annotations

import ctypes
import errno
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, messages_to_dict
from langgraph.checkpoint.sqlite import SqliteSaver

from demo.agent import READ_TOOLS
from demo.replay import canon
from fixtures.server import SERVER_NAME
from preflight.paths import RELATE_BIN, os_env
from preflight.resources import uri

#: Explicit hop bound of every variable-length pattern here, and the bound ``relate query``
#: is given: the demo servers refuse explicit bounds above 32 (--max-traversal-depth).
DEPTH = 32
#: A thread with more steps could hold a causal walk longer than DEPTH.
MAX_STEPS = DEPTH
#: The tracegraph console script installed next to this interpreter (agent-tracegraph).
TRACEGRAPH = Path(sys.executable).with_name(
    "tracegraph.exe" if sys.platform == "win32" else "tracegraph"
)
LABELS = ("Run", "Step", "Task", "Call", "Evidence", "Unresolved")
#: The refusals the guarded node logs without a tool key (``demo.agent.Guarded``).
UNKEYED = ("MULTI_CALL", "INVALID_CALL", "UNKNOWN_TOOL")
#: The reasons toolgraph 0.4.1 rejects a candidate it resolved to no tool (a null key).
UNRESOLVED = ("TOOL_NOT_FOUND", "AMBIGUOUS_TOOL")
log = logging.getLogger(__name__)
RELATIONSHIPS = (
    "IN_RUN",
    "CAUSED_BY",
    "ASKED",
    "SUGGESTED",
    "JUDGED",
    "JUDGED_UNRESOLVED",
    "MADE",
    "OF",
    "TARGETS",
    "BLOCKED_BY",
    "AT",
    "UNDER",
)
#: Values toolgraph 0.4.1's ``display_resource`` provably leaves unchanged: no scheme
#: separator and no percent sign, or a lowercase scheme followed only by unreserved
#: characters and slashes (no userinfo, query, fragment, quote or escape to strip).
_PLAIN = re.compile(r"[^%]*")
_SIMPLE_URI = re.compile(r"[a-z][a-z0-9+.-]*://[A-Za-z0-9._~/-]+")


class RcaError(RuntimeError):
    """The run's checkpoints, trace or store do not support a load; nothing is written."""


@dataclass
class Added:
    """What one checkpoint added to its parent's state."""

    messages: list = field(default_factory=list)
    gate_log: list[dict] = field(default_factory=list)


# --- reading the run ---


def snapshot(db: Path, dest: Path) -> None:
    """Copy a checkpoint database to ``dest`` as of one moment, opening it read-only.

    The readers below then work on the copy: LangGraph's saver opens a database
    read-write and sets it up (WAL mode, its tables) before it lists anything.
    """
    try:
        source = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
        with closing(source), closing(sqlite3.connect(dest)) as copy:
            source.backup(copy)
    except sqlite3.Error as exc:
        raise RcaError(f"the checkpoints could not be read: {exc}") from exc


def threads(db: Path) -> list[str]:
    """The thread ids in a checkpoint database, sorted (read-only)."""
    with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        return [r[0] for r in conn.execute("SELECT DISTINCT thread_id FROM checkpoints ORDER BY 1")]


def history(db: Path, thread: str) -> list:
    """The thread's checkpoints, oldest first."""
    with SqliteSaver.from_conn_string(str(db)) as saver:
        return list(reversed(list(saver.list({"configurable": {"thread_id": thread}}))))


def ingest(db: Path, thread: str, dest: Path) -> dict:
    """tracegraph's causal graph of one thread (its ``trace`` object)."""
    out = subprocess.run(
        [str(TRACEGRAPH), "ingest", "--sqlite", str(db), "--thread", thread, "-o", str(dest)],
        capture_output=True,
        text=True,
        env=os_env(),
        check=False,
    )
    if out.returncode != 0:
        raise RcaError(f"tracegraph ingest {thread}: {out.stderr.strip()[:500]}")
    return json.loads(dest.read_text(encoding="utf-8"))["trace"]


def answered(turn: Any) -> tuple[list, bool]:
    """The ids of the calls a turn wants answered, and whether the gate answers them.

    This is the agent's routing rule (``demo.agent.route``): one parsed call to a read tool
    goes to the tool node, which writes no gate-log row; every other turn with calls goes to
    the guarded node, which writes one row per call.
    """
    if not isinstance(turn, AIMessage):
        return [], False
    calls = [(c.get("id"), c.get("name"), False) for c in turn.tool_calls]
    calls += [(c.get("id"), c.get("name"), True) for c in turn.invalid_tool_calls]
    read = len(calls) == 1 and not calls[0][2] and calls[0][1] in READ_TOOLS
    return [c[0] for c in calls], bool(calls) and not read


def attribute(hist: list) -> dict[str, Added]:
    """Per checkpoint id, what it added to the checkpoint its ``parent_config`` names.

    The thread must be one chain (each parent is the checkpoint listed before it), and each
    checkpoint's messages (whole, not only their ids) and gate log must start with its
    parent's, compared type-aware (``demo.replay.canon``: 0, false and 1.0 differ). Every
    message it adds must carry an id no other step added. The tool results it adds must
    answer, one each, the calls of the turn that ends its parent's messages, and the
    gate-log rows it adds must be one per call when the gate answered that turn and none
    otherwise: a call left unanswered by the next step, a call without its row, a row
    without its call, and a row or a result on another step all stop here. A thread whose
    last checkpoint ends on a turn with calls is accepted: the checkpoints hold no answer
    and no gate decision for them, so there is no call to record (what happened after
    that checkpoint, they cannot say).
    """
    added: dict[str, Added] = {}
    writer: dict[str, str] = {}
    message_ids: set[str] = set()
    before: dict = {}
    for i, t in enumerate(hist):
        cid = t.config["configurable"]["checkpoint_id"]
        parent = (t.parent_config or {}).get("configurable", {}).get("checkpoint_id")
        expected = hist[i - 1].config["configurable"]["checkpoint_id"] if i else None
        if parent != expected:
            raise RcaError(f"checkpoint {cid}: parent {parent}, not one chain")
        values = t.checkpoint["channel_values"]
        pm, pg = before.get("messages", []), before.get("gate_log", [])
        m, g = list(values.get("messages", [])), list(values.get("gate_log", []))
        same_messages = canon(messages_to_dict(m[: len(pm)])) == canon(messages_to_dict(pm))
        if not same_messages or canon(g[: len(pg)]) != canon(pg):
            raise RcaError(f"checkpoint {cid} does not extend its parent")
        new_messages, new_rows = m[len(pm) :], g[len(pg) :]
        for message in new_messages:
            if not isinstance(message.id, str) or not message.id or message.id in message_ids:
                raise RcaError(f"checkpoint {cid} adds a message with no id of its own")
            message_ids.add(message.id)
        replies = [x.tool_call_id for x in new_messages if isinstance(x, ToolMessage)]
        rows = [row["tool_call_id"] for row in new_rows]
        calls, gated = answered(pm[-1] if pm else None)
        due = calls if gated else []
        if Counter(replies) != Counter(calls) or Counter(rows) != Counter(due):
            raise RcaError(
                f"checkpoint {cid}: its tool results and gate-log rows do not answer "
                "the calls of the turn before it one to one"
            )
        for row in new_rows:
            if row["tool_call_id"] in writer:
                raise RcaError(f"gate-log row {row['tool_call_id']} written twice")
            writer[row["tool_call_id"]] = cid
        added[cid] = Added(messages=new_messages, gate_log=new_rows)
        before = {"messages": m, "gate_log": g}
    return added


def tool_json(message: ToolMessage) -> Any:
    """A tool result's JSON body: a string, or LangChain's list of text blocks."""
    content = message.content
    if isinstance(content, list):
        content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
    try:
        return json.loads(content)
    except (TypeError, ValueError) as exc:
        raise RcaError(f"{message.name} result {message.tool_call_id} is not JSON") from exc


def model_calls(messages: list) -> dict[str, dict]:
    """Each tool call id the model wrote, parsed or not, with its recorded name and arguments."""
    calls: dict[str, dict] = {}
    for m in messages:
        if isinstance(m, AIMessage):
            for c in [*m.tool_calls, *m.invalid_tool_calls]:
                if not c.get("id"):
                    continue
                if c["id"] in calls:
                    raise RcaError(f"tool call id {c['id']} is used by two calls")
                calls[c["id"]] = c
    return calls


# --- the policy graph ---


def _query(store: Path, statement: str, **params: Any) -> list[dict]:
    args = ["query", "--database", str(store), "--read-only", "--jsonl"]
    args += ["--max-traversal-depth", str(DEPTH)]
    for name, value in params.items():
        args += ["--param", f"{name}={json.dumps(value)}"]
    out = subprocess.run(
        [str(RELATE_BIN), *args, statement],
        capture_output=True,
        text=True,
        env=os_env(),
        check=False,
    )
    if out.returncode != 0:
        raise RcaError(f"relate query: {out.stderr.strip()[:500]}")
    # a row ends at a line feed only: Relate writes U+2028 and U+0085 inside a string as
    # they are, and str.splitlines would cut the row there
    return [json.loads(line) for line in out.stdout.split("\n") if line.strip()]


def shown_unchanged(value: Any) -> bool:
    """Whether toolgraph 0.4.1 renders ``value`` into a path exactly as it is."""
    if not isinstance(value, str) or not value:
        return False
    if "://" not in value:
        return _PLAIN.fullmatch(value) is not None
    return _SIMPLE_URI.fullmatch(value) is not None


def shown(value: Any) -> str:
    """``value`` for an error message, only when toolgraph would display it as it is.

    toolgraph strips what a resource URI can carry besides the resource's name (userinfo,
    a query, a fragment); a message from here must not print what toolgraph withholds.
    """
    return repr(value) if shown_unchanged(value) else "<not shown>"


@dataclass
class PolicyGraph:
    """What the load links to, read once from the store the load writes to."""

    tools: set[str]
    governed: set[tuple[str, str]]  # (resource uri, DENY policy id)
    paths: dict[tuple[str, str], list[tuple[str | None, str]]]  # (tool key, path) -> pairs
    resources: set[str]


def deny_paths(store: Path) -> dict[tuple[str, str], list[tuple[str | None, str]]]:
    """Every DENY path toolgraph 0.4.1 renders from this store, keyed by (tool key, path),
    with the pair it names.

    Through a resource: ``(<tool>) -<READS|WRITES>-> (<uri>) -GOVERNED_BY-> (<policy>:DENY)``;
    on the tool itself: ``(<tool>) -GOVERNED_BY-> (<policy>:DENY)``. A resource or policy
    value toolgraph would display differently is refused, not guessed at.
    """
    paths: dict[tuple[str, str], list[tuple[str | None, str]]] = {}
    via_resource = _query(
        store,
        "MATCH (t:Tool)-[e:READS|WRITES]->(r:Resource)-[:GOVERNED_BY]->(p:Policy {effect: 'DENY'}) "
        "RETURN t.key AS key, t.name AS tool, type(e) AS mode, r.uri AS at, p.id AS policy",
    )
    on_tool = _query(
        store,
        "MATCH (t:Tool)-[:GOVERNED_BY]->(p:Policy {effect: 'DENY'}) "
        "RETURN t.key AS key, t.name AS tool, null AS mode, null AS at, p.id AS policy",
    )
    for r in [*via_resource, *on_tool]:
        for what in ("at", "policy") if r["at"] is not None else ("policy",):
            if not shown_unchanged(r[what]):
                name = "resource" if what == "at" else "policy"
                raise RcaError(
                    f"a {name} on a DENY path of tool {r['key']!r} would be displayed "
                    "differently by toolgraph"
                )
        if r["at"] is None:
            path = f"({r['tool']}) -GOVERNED_BY-> ({r['policy']}:DENY)"
        else:
            path = f"({r['tool']}) -{r['mode']}-> ({r['at']}) -GOVERNED_BY-> ({r['policy']}:DENY)"
        paths.setdefault((r["key"], path), []).append((r["at"], r["policy"]))
    return paths


def policy_graph(store: Path) -> PolicyGraph:
    tools = {r["key"] for r in _query(store, "MATCH (t:Tool) RETURN t.key AS key")}
    governed = {
        (r["at"], r["policy"])
        for r in _query(
            store,
            "MATCH (r:Resource)-[:GOVERNED_BY]->(p:Policy {effect: 'DENY'}) "
            "RETURN r.uri AS at, p.id AS policy",
        )
    }
    resources = {r["uri"] for r in _query(store, "MATCH (r:Resource) RETURN r.uri AS uri")}
    return PolicyGraph(tools, governed, deny_paths(store), resources)


def link_evidence(row: dict, graph: PolicyGraph) -> list[tuple[str | None, str]]:
    """The (resource, policy) pairs a gate-log row's evidence names, each one matched.

    ``DENY_DESCENDANT``/``DENY_ANCESTOR`` carry ``{at, policy}`` and need at least one;
    ``TOOL_NOT_ELIGIBLE`` carries toolgraph's ``{path}``, one per path toolgraph returned
    for the reason it rejected the tool, and none when the tool was refused for another
    reason (not granted, not in the eligible list, no such agent: ``preflight.gate``).
    The evidence must be a list of objects; each entry must match the store; pairs repeat
    at most once. Other codes carry no evidence to link and must carry none. A policy
    refusal whose paths were removed from the gate-log row reads as one without paths:
    the row alone holds no reason to tell them apart (the tool result beside it does).
    """
    code, evidence = row["code"], row.get("evidence")
    if not isinstance(evidence, list) or not all(isinstance(e, dict) for e in evidence):
        raise RcaError(f"{row['tool_call_id']}: its evidence is not a list of objects")
    if code in ("DENY_DESCENDANT", "DENY_ANCESTOR"):
        pairs = []
        for e in evidence:
            pair = (e.get("at"), e.get("policy"))
            if pair not in graph.governed:
                raise RcaError(
                    f"{row['tool_call_id']}: ({shown(pair[0])}, {shown(pair[1])}) is not a "
                    "GOVERNED_BY DENY edge"
                )
            pairs.append(pair)
    elif code == "TOOL_NOT_ELIGIBLE":
        pairs = []
        for e in evidence:
            matched = graph.paths.get((row["tool"], e.get("path")))
            if not matched:
                raise RcaError(
                    f"{row['tool_call_id']}: its evidence path is not a DENY path of "
                    f"{row['tool']!r} in the store"
                )
            if len(matched) > 1:
                raise RcaError(f"{row['tool_call_id']}: its evidence path names several pairs")
            pairs.append(matched[0])
    else:
        if evidence:
            raise RcaError(f"{row['tool_call_id']}: {code} carries evidence this load cannot link")
        return []
    if not pairs and code != "TOOL_NOT_ELIGIBLE":
        raise RcaError(f"{row['tool_call_id']}: {code} without evidence")
    return list(dict.fromkeys(pairs))


# --- the document one thread loads ---


def argument_targets(row: dict, call: dict, graph: PolicyGraph) -> list[dict]:
    """The resources the gate validated the call's arguments as, from its gate-log row.

    The gate records them on an ALLOW and on a containment refusal only, one per argument;
    a row written before it recorded them has no ``targets`` and gets no edge. Each must
    be the model's own argument and name a resource in the store.
    """
    cid = row["tool_call_id"]
    if "targets" not in row:
        return []
    targets, args = row["targets"], call.get("args")
    if not isinstance(targets, list):
        raise RcaError(f"{cid}: the gate-log row's targets are not a list")
    validated = row["tool"] is not None and (
        row["executed"] is True or row["code"] in {"DENY_ANCESTOR", "DENY_DESCENDANT"}
    )
    if not validated:
        if targets:
            raise RcaError(f"{cid}: targets on a row whose arguments the gate did not validate")
        return []
    if not isinstance(args, dict):
        raise RcaError(f"{cid}: a validated call has no argument object")
    out = []
    for t in targets:
        if (
            not isinstance(t, dict)
            or set(t) != {"param", "id"}
            or not isinstance(t["param"], str)
            or not isinstance(t["id"], str)
            or t["param"] not in args
            or args[t["param"]] != t["id"]
        ):
            raise RcaError(f"{cid}: a recorded target is not the call's argument")
        if uri(t["id"]) not in graph.resources:
            raise RcaError(f"{cid}: target {t['param']} names no resource in the store")
        out.append({"param": t["param"], "uri": uri(t["id"])})
    if sorted(t["param"] for t in targets) != sorted(args):
        raise RcaError(f"{cid}: the recorded targets are not one per argument of the call")
    return out


def document(thread: str, trace: dict, added: dict[str, Added], graph: PolicyGraph) -> dict:
    """The rows one thread loads, every reference checked against the trace or the store."""
    steps = trace["steps"]
    if len(steps) > MAX_STEPS:
        raise RcaError(f"{thread}: {len(steps)} steps, more than {MAX_STEPS}")
    ids = {s["step_id"] for s in steps}
    if ids != set(added):
        raise RcaError(f"{thread}: tracegraph's steps are not the thread's checkpoints")
    calls = model_calls([m for a in added.values() for m in a.messages])
    doc: dict = {
        "run": thread,
        "trace_id": trace["trace"]["trace_id"],
        "steps": [],
        "edges": [],
        "tasks": [],
        "suggested": [],
        "judged": [],
        "unresolved": [],
        "calls": [],
    }

    def tool(key: Any, where: str) -> str:
        if key not in graph.tools:
            raise RcaError(f"{thread}: {where} names {key!r}, which is not a tool in the store")
        return key

    for s in sorted(steps, key=lambda s: s["seq"]):
        sid = s["step_id"]
        doc["steps"].append(
            {
                k: s.get(k)
                for k in ("step_id", "seq", "name", "status", "error_msg", "projection_lossy")
            }
        )
        for m in added[sid].messages:
            if isinstance(m, HumanMessage):
                doc["tasks"].append({"step_id": sid, "message_id": m.id, "text": m.content})
            elif isinstance(m, ToolMessage) and m.name == "search_tools" and m.status == "success":
                for rank, r in enumerate(tool_json(m)["results"], 1):
                    doc["suggested"].append(
                        {
                            "step_id": sid,
                            "key": tool(r["key"], "search_tools"),
                            "rank": rank,
                            "score": r["score"],
                        }
                    )
            elif (
                isinstance(m, ToolMessage) and m.name == "eligible_tools" and m.status == "success"
            ):
                body = tool_json(m)
                for key in body["eligible"]:
                    doc["judged"].append(
                        {
                            "step_id": sid,
                            "key": tool(key, "eligible_tools"),
                            "eligible": True,
                            "reason": None,
                        }
                    )
                for r in body["rejected"]:
                    if (
                        not isinstance(r, dict)
                        or "tool_key" not in r
                        or not isinstance(r.get("candidate"), str)
                        or not isinstance(r.get("reason"), str)
                        or (r["tool_key"] is None and r["reason"] not in UNRESOLVED)
                    ):
                        raise RcaError(
                            f"{thread}: eligible_tools result {m.tool_call_id} has a rejected "
                            "row that is not toolgraph's"
                        )
                    if r["tool_key"] is None:  # toolgraph resolved the candidate to no tool
                        doc["unresolved"].append(
                            {
                                "step_id": sid,
                                "candidate": r.get("candidate"),
                                "reason": r.get("reason"),
                            }
                        )
                        continue
                    doc["judged"].append(
                        {
                            "step_id": sid,
                            "key": tool(r["tool_key"], "eligible_tools"),
                            "eligible": False,
                            "reason": r.get("reason"),
                        }
                    )
        for row in added[sid].gate_log:
            cid = row["tool_call_id"]
            if cid not in calls:
                raise RcaError(f"{thread}: gate-log row {cid} answers no call the model wrote")
            name = calls[cid]["name"]
            if row["tool"] is None:
                if row["code"] not in UNKEYED:
                    raise RcaError(f"{thread}: gate-log row {cid} ({row['code']}) names no tool")
            elif tool(row["tool"], f"call {cid}") != f"{SERVER_NAME}::{name}":
                raise RcaError(
                    f"{thread}: gate-log row {cid} is for {row['tool']!r}, but the model "
                    f"called {name!r}"
                )
            doc["calls"].append(
                {
                    "step_id": sid,
                    "tool_call_id": cid,
                    "name": name,
                    "targets": argument_targets(row, calls[cid], graph),
                    "tool": row["tool"],
                    "code": row["code"],
                    "executed": row["executed"],
                    "evidence": [{"at": a, "policy": p} for a, p in link_evidence(row, graph)],
                }
            )
    for e in trace["edges"]:
        if e["type"] != "CAUSED_BY":
            continue
        if e["src"] not in ids or e["dst"] not in ids:
            raise RcaError(f"{thread}: a CAUSED_BY edge names a step the trace does not hold")
        doc["edges"].append({"src": e["src"], "dst": e["dst"], "origin": e.get("origin")})
    return doc


def expected_counts(docs: list[dict]) -> dict[str, int]:
    """How many nodes of each label and relationships of each type the documents write."""
    c: Counter = Counter()
    for d in docs:
        c["Run"] += 1
        c["Step"] += len(d["steps"])
        c["IN_RUN"] += len(d["steps"])
        c["CAUSED_BY"] += len(d["edges"])
        c["Task"] += len(d["tasks"])
        c["ASKED"] += len(d["tasks"])
        c["SUGGESTED"] += len(d["suggested"])
        c["JUDGED"] += len(d["judged"])
        c["Unresolved"] += len(d["unresolved"])
        c["JUDGED_UNRESOLVED"] += len(d["unresolved"])
        c["Call"] += len(d["calls"])
        c["MADE"] += len(d["calls"])
        c["OF"] += sum(1 for x in d["calls"] if x["tool"] is not None)
        c["TARGETS"] += sum(len(x.get("targets", [])) for x in d["calls"])
        n = sum(len(x["evidence"]) for x in d["calls"])
        c["Evidence"] += n
        c["BLOCKED_BY"] += n
        c["UNDER"] += n
        c["AT"] += sum(1 for x in d["calls"] for e in x["evidence"] if e["at"] is not None)
    return {k: c[k] for k in (*LABELS, *RELATIONSHIPS)}


# --- writing and reading the RCA store ---

LOAD = """
CREATE (run:Run {thread_id: $doc.run, trace_id: $doc.trace_id})
WITH run
UNWIND $doc.steps AS s
CREATE (:Step {step_id: s.step_id, seq: s.seq, name: s.name, status: s.status,
               error_msg: s.error_msg, projection_lossy: s.projection_lossy})-[:IN_RUN]->(run)
WITH count(*) AS steps
UNWIND (CASE WHEN size($doc.edges) = 0 THEN [null] ELSE $doc.edges END) AS e
OPTIONAL MATCH (a:Step {step_id: e.src})-[:IN_RUN]->(:Run {thread_id: $doc.run}),
               (b:Step {step_id: e.dst})-[:IN_RUN]->(:Run {thread_id: $doc.run})
FOREACH (_ IN CASE WHEN a IS NULL THEN [] ELSE [1] END |
  CREATE (a)-[:CAUSED_BY {origin: e.origin}]->(b))
WITH count(*) AS edges
UNWIND (CASE WHEN size($doc.tasks) = 0 THEN [null] ELSE $doc.tasks END) AS t
OPTIONAL MATCH (s:Step {step_id: t.step_id})-[:IN_RUN]->(:Run {thread_id: $doc.run})
FOREACH (_ IN CASE WHEN s IS NULL THEN [] ELSE [1] END |
  CREATE (s)-[:ASKED]->(:Task {message_id: t.message_id, text: t.text}))
WITH count(*) AS tasks
UNWIND (CASE WHEN size($doc.suggested) = 0 THEN [null] ELSE $doc.suggested END) AS g
OPTIONAL MATCH (s:Step {step_id: g.step_id})-[:IN_RUN]->(:Run {thread_id: $doc.run}),
               (tool:Tool {key: g.key})
FOREACH (_ IN CASE WHEN tool IS NULL THEN [] ELSE [1] END |
  CREATE (s)-[:SUGGESTED {rank: g.rank, score: g.score}]->(tool))
WITH count(*) AS suggested
UNWIND (CASE WHEN size($doc.judged) = 0 THEN [null] ELSE $doc.judged END) AS j
OPTIONAL MATCH (s:Step {step_id: j.step_id})-[:IN_RUN]->(:Run {thread_id: $doc.run}),
               (tool:Tool {key: j.key})
FOREACH (_ IN CASE WHEN tool IS NULL THEN [] ELSE [1] END |
  CREATE (s)-[:JUDGED {eligible: j.eligible, reason: j.reason}]->(tool))
WITH count(*) AS judged
UNWIND (CASE WHEN size($doc.unresolved) = 0 THEN [null] ELSE $doc.unresolved END) AS u
OPTIONAL MATCH (s:Step {step_id: u.step_id})-[:IN_RUN]->(:Run {thread_id: $doc.run})
FOREACH (_ IN CASE WHEN s IS NULL THEN [] ELSE [1] END |
  CREATE (s)-[:JUDGED_UNRESOLVED]->(:Unresolved {candidate: u.candidate, reason: u.reason}))
WITH count(*) AS unresolved
UNWIND (CASE WHEN size($doc.calls) = 0 THEN [null] ELSE $doc.calls END) AS c
OPTIONAL MATCH (s:Step {step_id: c.step_id})-[:IN_RUN]->(:Run {thread_id: $doc.run})
OPTIONAL MATCH (tool:Tool {key: c.tool})
FOREACH (_ IN CASE WHEN s IS NULL THEN [] ELSE [1] END |
  CREATE (s)-[:MADE]->(call:Call {tool_call_id: c.tool_call_id, name: c.name, code: c.code,
                                  executed: c.executed})
  FOREACH (_ IN CASE WHEN tool IS NULL THEN [] ELSE [1] END | CREATE (call)-[:OF]->(tool))
  FOREACH (ev IN c.evidence |
    CREATE (call)-[:BLOCKED_BY]->(x:Evidence {at: ev.at, policy: ev.policy})))
WITH count(*) AS calls
UNWIND $doc.calls AS c
UNWIND c.targets AS target
MATCH (:Run {thread_id: $doc.run})<-[:IN_RUN]-(:Step {step_id: c.step_id})
      -[:MADE]->(call:Call {tool_call_id: c.tool_call_id})
MATCH (r:Resource {uri: target.uri})
CREATE (call)-[:TARGETS {param: target.param}]->(r)
WITH count(*) AS targets
MATCH (:Run {thread_id: $doc.run})<-[:IN_RUN]-(:Step)-[:MADE]->(:Call)-[:BLOCKED_BY]->(x:Evidence)
WHERE NOT (x)-[:UNDER]->()
OPTIONAL MATCH (p:Policy {id: x.policy})
OPTIONAL MATCH (r:Resource {uri: x.at})
FOREACH (_ IN CASE WHEN p IS NULL THEN [] ELSE [1] END | CREATE (x)-[:UNDER]->(p))
FOREACH (_ IN CASE WHEN r IS NULL THEN [] ELSE [1] END | CREATE (x)-[:AT]->(r))
RETURN count(*) AS evidence
"""

COUNT_LABEL = "MATCH (n:{label}) RETURN count(n) AS n"
COUNT_REL = "MATCH ()-[r:{rel}]->() RETURN count(r) AS n"


def _write(store: Path, statement: str, **files: Path) -> None:
    args = ["query", "--database", str(store), "--jsonl"]
    for name, path in files.items():
        args += ["--fetch-params", f"{name}={path}"]
    out = subprocess.run(
        [str(RELATE_BIN), *args, statement],
        capture_output=True,
        text=True,
        env=os_env(),
        check=False,
    )
    if out.returncode != 0:
        raise RcaError(f"relate query (load): {out.stderr.strip()[:500]}")


def counts(store: Path) -> dict[str, int]:
    out = {lb: _query(store, COUNT_LABEL.format(label=lb))[0]["n"] for lb in LABELS}
    out |= {r: _query(store, COUNT_REL.format(rel=r))[0]["n"] for r in RELATIONSHIPS}
    return out


def rename_noreplace(src: Path, dst: Path) -> None:
    """Rename ``src`` to ``dst`` in one step that fails if anything is at ``dst``.

    ``os.rename`` is not that: POSIX lets it replace an empty directory. Linux has
    ``renameat2(RENAME_NOREPLACE)`` and macOS ``renamex_np(RENAME_EXCL)``; Python's ``os``
    offers neither. Where the operation is missing (another platform, an older C library,
    a filesystem without it) this raises and renames nothing; it never falls back to a
    rename that could replace.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    a, b = os.fsencode(src), os.fsencode(dst)
    if b"\0" in a or b"\0" in b:  # C would stop reading the path there
        raise ValueError("embedded null byte")
    try:
        if sys.platform == "darwin":
            call = libc.renamex_np
            call.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
            failed = call(a, b, 0x4)  # RENAME_EXCL
        elif sys.platform.startswith("linux"):
            call = libc.renameat2
            call.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            ]
            failed = call(-100, a, -100, b, 0x1)  # AT_FDCWD twice, RENAME_NOREPLACE
        else:
            raise OSError(errno.ENOSYS, "no rename that refuses to replace", str(dst))
    except AttributeError as exc:
        raise OSError(errno.ENOSYS, "no rename that refuses to replace", str(dst)) from exc
    if failed:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(dst))


def discard(tmp: Path) -> str | None:
    """Remove a build's own temporary directory; what to report if that fails."""
    try:
        shutil.rmtree(tmp)
    except OSError as exc:
        return f"{tmp} was left behind and could not be removed: {exc}"
    return None


def build(workdir: Path) -> Path:
    """Write ``<workdir>/rca`` from the run in ``workdir``; a build that fails before it
    publishes leaves none.

    ``workdir`` is resolved once, so a symbolic link to it that changes later changes
    nothing. Nothing is made or removed before it is seen to hold a run and no ``rca``.
    The build then works in a directory ``tempfile.mkdtemp`` makes for it inside
    ``workdir``, so it is this build's alone, and removes that directory and nothing else.
    The run's store is cloned there first and everything after reads that clone: every
    thread's document is built and checked against it before anything is written to it,
    and after the load every label and relationship type this module writes is counted
    against the documents. The checkpoints are copied there too and read from the copy,
    so the run's database file is not changed.

    ``rca`` appears only as the finished store, when the clone, every load and the count
    have succeeded and their processes have exited, in one rename that replaces nothing
    (``rename_noreplace``). That rename is the commit: before it this call has made no
    ``rca``, after it the store stays whatever happens next, and a caller must never
    remove ``rca`` because a build failed or was interrupted.

    Limits. A build killed outright leaves its ``.rca-<random>`` directory, with data
    derived from the checkpoints, behind; it blocks no later build and nothing here ever
    removes it, since a later build cannot know whose it is. A run owns its work
    directory, so two builds of one run are not kept apart: both may do the work, and at
    most one publishes; the other fails at the rename and leaves the first one's store.
    """
    workdir = workdir.resolve()
    db, store, rca = workdir / "checkpoints.sqlite", workdir / "store", workdir / "rca"
    if not (workdir.is_dir() and db.is_file() and store.is_dir()):
        raise RcaError(f"{workdir} is not a run's work directory (checkpoints.sqlite, store)")
    if rca.is_symlink() or rca.exists():
        raise RcaError(f"{rca} exists; an RCA store is built once per run")
    try:
        tmp = Path(tempfile.mkdtemp(dir=workdir, prefix=".rca-"))
    except OSError as exc:
        raise RcaError(f"no temporary directory in {workdir}: {exc.strerror}") from exc
    try:
        staging = tmp / "store"
        clone = subprocess.run(
            [str(RELATE_BIN), "clone", str(store), str(staging)],
            capture_output=True,
            text=True,
            env=os_env(),
            check=False,
        )
        if clone.returncode != 0:
            raise RcaError(f"relate clone: {clone.stderr.strip()[:500]}")
        if any(counts(staging).values()):
            raise RcaError("the run's store already holds RCA nodes")
        graph = policy_graph(staging)
        checkpoints = tmp / "checkpoints.sqlite"
        snapshot(db, checkpoints)
        docs: list[dict] = []
        for thread in threads(checkpoints):
            trace = ingest(checkpoints, thread, tmp / f"trace-{len(docs)}.json")
            history_ = history(checkpoints, thread)
            docs.append(document(thread, trace, attribute(history_), graph))
        for i, doc in enumerate(docs):
            path = tmp / f"load-{i}.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            _write(staging, LOAD, doc=path)
        written, expected = counts(staging), expected_counts(docs)
        if written != expected:
            raise RcaError(f"wrote {written}, expected {expected}")
        try:
            rename_noreplace(staging, rca)
        except FileExistsError as exc:
            raise RcaError(f"{rca} exists; an RCA store is built once per run") from exc
        except OSError as exc:
            raise RcaError(f"{rca} could not be written: {exc.strerror}") from exc
    except BaseException as exc:
        if left := discard(tmp):
            exc.add_note(left)
        raise
    if left := discard(tmp):
        log.warning("%s", left)  # logged, not raised: the store is published
    return rca


QUERIES = {
    "refusals": (
        "Every call the gate did not allow, and what blocked it",
        "MATCH (run:Run)<-[:IN_RUN]-(s:Step)-[:MADE]->(c:Call) WHERE c.code <> 'ALLOW' "
        "OPTIONAL MATCH (c)-[:BLOCKED_BY]->(x:Evidence)-[:UNDER]->(p:Policy) "
        "RETURN run.thread_id AS thread, s.seq AS step, c.tool_call_id AS call, c.name AS name, "
        "c.code AS code, x.at AS at, p.id AS policy "
        "ORDER BY thread, step, call, at, policy",
    ),
    "requests": (
        "For each policy refusal: the request it served, the rank search gave the tool, "
        "and what toolgraph said about the tool in between",
        "MATCH (run:Run)<-[:IN_RUN]-(s:Step)-[:MADE]->(c:Call)-[:OF]->(t:Tool) "
        "WHERE (c)-[:BLOCKED_BY]->(:Evidence) "
        "MATCH path = (s)-[:CAUSED_BY*1..32]->(:Step)-[:ASKED]->(task:Task) "
        "WITH run, s, c, t, task, length(path) AS hops ORDER BY hops "
        "WITH run, s, c, t, collect(task)[0] AS task, min(hops) AS hops "
        "OPTIONAL MATCH q = (s)-[:CAUSED_BY*1..32]->(:Step)-[g:SUGGESTED]->(t) "
        "WHERE length(q) < hops "
        "WITH run, s, c, t, task, hops, min(g.rank) AS rank "
        "OPTIONAL MATCH r = (s)-[:CAUSED_BY*1..32]->(:Step)-[j:JUDGED]->(t) "
        "WHERE length(r) < hops "
        "RETURN run.thread_id AS thread, s.seq AS step, task.text AS request, c.name AS name, "
        "c.code AS code, rank AS search_rank, collect(DISTINCT j.eligible) AS eligible, "
        "collect(DISTINCT j.reason) AS reasons ORDER BY thread, step",
    ),
    "policies": (
        "Refusals per policy, across threads",
        "MATCH (run:Run)<-[:IN_RUN]-(:Step)-[:MADE]->(c:Call)-[:BLOCKED_BY]->(:Evidence)"
        "-[:UNDER]->(p:Policy) "
        "WITH p, c, run.thread_id AS thread ORDER BY thread "
        "RETURN p.id AS policy, count(DISTINCT c) AS refusals, "
        "collect(DISTINCT thread) AS threads ORDER BY policy",
    ),
}


def run_queries(rca: Path) -> dict[str, list[dict]]:
    return {name: _query(rca, statement) for name, (_, statement) in QUERIES.items()}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: scripts/rca <workdir>   (a finished run's --workdir)", file=sys.stderr)
        return 2
    try:
        rca = build(Path(args[0]))
        results = run_queries(rca)
    except RcaError as exc:
        for line in (str(exc), *getattr(exc, "__notes__", ())):
            print(f"rca: {line}", file=sys.stderr)
        return 1
    print(f"rca store: {rca}")
    for name, rows in results.items():
        print(f"\n{QUERIES[name][0]}:")
        for row in rows:
            print("  " + json.dumps(row, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
