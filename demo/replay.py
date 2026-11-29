"""Replay: recorded (or hand-scripted) model turns, everything else real.

A replay file (YAML) has ``source: scripted`` or ``source: recorded`` and a
list of threads. Each thread has a task (the HumanMessage) and steps; a step
is the ToolMessages the model must have just received (``expect``) and the
AIMessage it answers with (``ai``). The first step expects nothing: its input
must end with the task. A thread can go on after an answer with no tool call:
the next step then gives the person's next message as ``task`` instead of
``expect``, and the run sends it into the same thread (same checkpoint).

An expect row is ``{tool_call_id, name, status, content}`` where ``content``
is the whole JSON body of the ToolMessage after ``normalize`` (two explicit
rules for values that change between runs). Nothing else is dropped or
projected, and values compare as JSON (``canon``), so ``0`` is not ``false``.

``ScriptedModel`` checks its input before every answer: the ToolMessages since
the last AIMessage must equal the step's ``expect`` rows or it raises
``ReplayMismatch``. A replay therefore cannot drift past a wrong tool result.

After all threads, ``__main__.run_replay`` reopens the checkpoint file with a
new connection and compares every stored message with the live run (full
dicts) and with the script (the same rows), then the executed calls, the
demo root's complete file manifest (``manifest``), and that no approval token
reached the checkpoint files.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from demo.agent import FIXTURE_TOOLS, READ_TOOLS
from fixtures.server import SERVER_NAME
from preflight import approval
from preflight.gate import CODES

# Codes with which the gate (or the guarded node) refuses before the server is asked.
GATE_REFUSALS = (frozenset(CODES) - {"ALLOW"}) | {"UNKNOWN_TOOL", "INVALID_CALL"}

SOURCES = ("scripted", "recorded")
_ROW_KEYS = {"tool_call_id", "name", "status", "content"}
# read_cypher's per-query timings and plan cache state (Relate 1.1.0), measured:
# the only top-level keys of its body that change between identical runs.
READ_CYPHER_VOLATILE = frozenset(
    {
        "elapsed_ms",
        "execute_ms",
        "lex_parse_ms",
        "lower_ms",
        "parse_ms",
        "plan_ms",
        "result_generation_ms",
        "rewrite_ms",
        "plan_cache",
    }
)
TOOLGRAPH_TOOLS = frozenset({"eligible_tools", "selection_explain", "check_access"})
INSTANCE = "<instance>"


class ReplayError(ValueError):
    """The replay file is malformed."""


class ReplayMismatch(AssertionError):
    """The run diverged from the script."""


def text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


def canon(value: Any) -> str:
    """Type-aware comparison key: JSON with sorted keys, so 0, false and 0.0 differ."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=lambda o: f"<{type(o).__name__}:{o!r}>",
    )


def same(a: Any, b: Any) -> bool:
    return canon(a) == canon(b)


def _replace_instance(value: Any, instance_id: str) -> Any:
    if isinstance(value, dict):
        return {
            k: (
                INSTANCE
                if k in ("instance_id", "graph_instance_id") and v == instance_id
                else _replace_instance(v, instance_id)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_replace_instance(v, instance_id) for v in value]
    return value


def normalize(name: str, body: Any, instance_id: str) -> Any:
    """Two rules, nothing else:

    - ``read_cypher``: the top-level keys in ``READ_CYPHER_VOLATILE`` are removed;
    - toolgraph tools: an ``instance_id`` / ``graph_instance_id`` equal to this
      run's store instance id becomes ``"<instance>"``. Any other value stays,
      so two different ids can never both pass.
    """
    if name == "read_cypher" and isinstance(body, dict):
        return {k: v for k, v in body.items() if k not in READ_CYPHER_VOLATILE}
    if name in TOOLGRAPH_TOOLS:
        return _replace_instance(body, instance_id)
    return body


def content_of(message: ToolMessage, instance_id: str) -> Any:
    text = text_of(message.content)
    try:
        body = json.loads(text)
    except ValueError:
        return {"unparsed": text}
    return normalize(message.name, body, instance_id)


@dataclass(frozen=True)
class Step:
    expect: tuple[dict, ...]
    ai: AIMessage
    task: str | None = None  # a later human turn starts here


@dataclass(frozen=True)
class Thread:
    id: str
    task: str
    steps: tuple[Step, ...]
    executed: tuple[dict, ...]
    files: dict = field(default_factory=dict)

    @property
    def human(self) -> HumanMessage:
        return HumanMessage(self.task, id=f"human-{self.id}")

    def human_at(self, index: int) -> HumanMessage:
        """The HumanMessage step ``index`` answers: the task, or that step's own."""
        if index == 0:
            return self.human
        step = self.steps[index]
        if step.task is None:
            raise ValueError(f"{self.id} step {index} starts no human turn")
        n = 1 + sum(1 for s in self.steps[1 : index + 1] if s.task is not None)
        return HumanMessage(step.task, id=f"human-{self.id}-{n}")

    @property
    def humans(self) -> list[HumanMessage]:
        """Every human turn, in order; the run sends each after the previous answer."""
        return [self.human_at(i) for i, s in enumerate(self.steps) if i == 0 or s.task is not None]


@dataclass(frozen=True)
class Replay:
    source: str
    threads: tuple[Thread, ...]
    #: What the run's RCA store must answer (``preflight/rca.py`` ``QUERIES``): the rows
    #: of each query, by its name. None when the file has no ``rca`` section.
    rca: dict[str, list] | None = None


def _ai(data: dict) -> AIMessage:
    """A scripted turn. Unless the file gives its own, ``response_metadata`` and
    ``additional_kwargs`` carry the turn's id as sentinels, so a checkpoint
    serializer that drops either field fails the row comparison
    (as in spikes/probe_langgraph.py)."""
    calls = [
        {"id": c["id"], "name": c["name"], "args": c.get("args", {}), "type": "tool_call"}
        for c in data.get("tool_calls", [])
    ]
    invalid = [
        {
            "id": c["id"],
            "name": c["name"],
            "args": c["args"],
            "error": c.get("error"),
            "type": "invalid_tool_call",
        }
        for c in data.get("invalid_tool_calls", [])
    ]
    return AIMessage(
        id=data["id"],
        content=data.get("content", ""),
        tool_calls=calls,
        invalid_tool_calls=invalid,
        response_metadata=data.get("response_metadata", {"replay": data["id"]}),
        additional_kwargs=data.get("additional_kwargs", {"replay_kw": data["id"]}),
    )


def _files(spec: object, where: str) -> dict:
    if (
        not isinstance(spec, dict)
        or set(spec) != {"dirs", "files"}
        or not isinstance(spec["files"], dict)
    ):
        raise ReplayError(f"{where}: files must be {{dirs: [...], files: {{path: content}}}}")
    return {"dirs": sorted(spec["dirs"]), "files": dict(sorted(spec["files"].items()))}


def load_replay(path: Path) -> Replay:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("source") not in SOURCES:
        raise ReplayError(f"{path}: source must be one of {SOURCES}")
    threads = []
    for t in data["threads"]:
        _comparable(t, f"{t['id']}")
        steps = []
        pending: list[str] = []
        for i, s in enumerate(t["steps"]):
            _readable(s["ai"].get("content", ""), f"{t['id']} step {i}")
            expect = tuple(s.get("expect", []))
            for row in expect:
                if set(row) != _ROW_KEYS:
                    raise ReplayError(f"{t['id']} step {i}: expect rows have exactly {_ROW_KEYS}")
            if [r["tool_call_id"] for r in expect] != pending:
                raise ReplayError(f"{t['id']} step {i}: expect must answer {pending}")
            task = s.get("task")
            if i > 0 and not pending and not isinstance(task, str):
                raise ReplayError(f"{t['id']} step {i}: after a final answer, a step starts a task")
            if task is not None and (i == 0 or pending or not isinstance(task, str) or not task):
                raise ReplayError(f"{t['id']} step {i}: a task follows a final answer only")
            ai = _ai(s["ai"])
            pending = [c["id"] for c in ai.tool_calls + ai.invalid_tool_calls]
            steps.append(Step(expect, ai, task))
        if pending:
            raise ReplayError(f"{t['id']}: the last step must be an answer with no tool call")
        if not isinstance(t.get("executed", []), list):
            raise ReplayError(f"{t['id']}: executed must be a list")
        threads.append(
            Thread(
                id=t["id"],
                task=t["task"],
                steps=tuple(steps),
                executed=tuple(t.get("executed", [])),
                files=_files(t.get("files"), t["id"]),
            )
        )
    return Replay(data["source"], tuple(threads), _rca(data.get("rca"), path))


def _comparable(thread: dict, where: str) -> None:
    """Refuse at load a thread the run could not compare afterwards: ``same`` sorts keys,
    so a mapping with keys of two types (YAML allows ``{1: a, b: c}``) or a NaN would
    stop the check, or the printed story, with an exception instead of a result."""
    try:
        canon(thread)
    except (TypeError, ValueError) as exc:
        raise ReplayError(f"{where}: must be JSON values under string keys ({exc})") from exc


def _readable(content: object, where: str) -> None:
    """A turn's content is text: a string, or blocks whose ``text`` is one (``text_of``)."""
    try:
        text_of(content)
    except TypeError as exc:
        raise ReplayError(f"{where}: the turn's content must be text ({exc})") from exc


def _rca(spec: object, where: object) -> dict[str, list] | None:
    if spec is None:
        return None
    if not isinstance(spec, dict) or not all(
        isinstance(name, str) and isinstance(rows, list) and all(isinstance(r, dict) for r in rows)
        for name, rows in spec.items()
    ):
        raise ReplayError(f"{where}: rca must be {{query name: [row, ...]}}")
    try:
        canon(spec)  # what the comparison will do: refuse here what it could not compare
    except (TypeError, ValueError) as exc:
        raise ReplayError(f"{where}: rca must be JSON values under string keys ({exc})") from exc
    return spec


def tool_row(message: ToolMessage, instance_id: str) -> dict:
    return {
        "tool_call_id": message.tool_call_id,
        "name": message.name,
        "status": message.status,
        "content": content_of(message, instance_id),
    }


def ai_row(message: AIMessage) -> dict:
    return {
        "id": message.id,
        "content": text_of(message.content),
        "tool_calls": [{k: c[k] for k in ("id", "name", "args")} for c in message.tool_calls],
        "invalid_tool_calls": list(message.invalid_tool_calls),
        "response_metadata": message.response_metadata,
        "additional_kwargs": message.additional_kwargs,
    }


class ScriptedModel(BaseChatModel):
    """Answers with the thread's scripted AIMessages, after checking what it was given."""

    thread: Thread
    instance_id: str
    _next: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "preflight-scripted"

    @property
    def consumed(self) -> int:
        return self._next

    def _check_input(self, messages: list[BaseMessage], step: Step) -> None:
        tail: list[ToolMessage] = []
        for m in reversed(messages):
            if not isinstance(m, ToolMessage):
                break
            tail.insert(0, m)
        before = messages[len(messages) - len(tail) - 1]
        if self._next == 0 or step.task is not None:
            human = self.thread.human_at(self._next)
            if tail or not isinstance(before, HumanMessage) or before.content != human.content:
                raise ReplayMismatch(
                    f"{self.thread.id} step {self._next}: input does not end with the task"
                )
            return
        got = [tool_row(m, self.instance_id) for m in tail]
        want = list(step.expect)
        if not same(got, want):
            raise ReplayMismatch(
                f"{self.thread.id} step {self._next}: tool results differ\n"
                f"  got:  {json.dumps(got, sort_keys=True)}\n"
                f"  want: {json.dumps(want, sort_keys=True)}"
            )

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self._next >= len(self.thread.steps):
            raise ReplayMismatch(f"{self.thread.id}: the model was called after the last step")
        step = self.thread.steps[self._next]
        self._check_input(messages, step)
        self._next += 1
        return ChatResult(generations=[ChatGeneration(message=step.ai.model_copy(deep=True))])


def expected_rows(thread: Thread) -> list[dict]:
    rows: list[dict] = [{"type": "human", "id": thread.human.id, "content": thread.task}]
    for i, step in enumerate(thread.steps):
        if i > 0 and step.task is not None:
            human = thread.human_at(i)
            rows.append({"type": "human", "id": human.id, "content": human.content})
        rows += [{"type": "tool"} | r for r in step.expect]
        rows.append({"type": "ai"} | ai_row(step.ai))
    return rows


def expected_gate_log(thread: Thread) -> list[dict]:
    """The guarded node's log rows the script implies, derived independently of the run.

    Calls in a multi-call turn (parsed or not), a single call whose arguments
    did not parse, and single calls to anything but a read tool reach the
    guarded node. Its row carries the body's code and evidence; the
    call executed when the gate allowed it (the fixture server answered,
    successfully or not), i.e. when the code is not one the gate refuses with.
    A call that executed or that a containment policy refused had its arguments
    validated, so its row names each of them as a target, in parameter order.
    """
    contents = {r["tool_call_id"]: r["content"] for s in thread.steps for r in s.expect}
    rows = []
    for step in thread.steps:
        calls = [(c, False) for c in step.ai.tool_calls]
        calls += [(c, True) for c in step.ai.invalid_tool_calls]
        multi = len(calls) > 1
        for call, invalid in calls:
            if not multi and not invalid and call["name"] in READ_TOOLS:
                continue
            body = contents[call["id"]]
            fixture = not invalid and call["name"] in FIXTURE_TOOLS
            key = f"{SERVER_NAME}::{call['name']}" if fixture else None
            code = body["code"]
            executed = code not in GATE_REFUSALS
            validated = key is not None and not multi
            validated &= executed or code in {"DENY_ANCESTOR", "DENY_DESCENDANT"}
            args = call["args"] if validated else {}
            rows.append(
                {
                    "tool_call_id": call["id"],
                    "tool": None if multi else key,
                    "args": call["args"],
                    "code": code,
                    "evidence": body.get("evidence", []),
                    "executed": executed,
                    "targets": [{"param": k, "id": args[k]} for k in sorted(args)],
                }
            )
    return rows


def expected_errors(thread: Thread) -> list[dict]:
    """The ``error`` values the script implies, one per guarded turn that did not succeed,
    each with the ids of the gate-log rows that turn writes (``rows``).

    A multi-call turn is ``MULTI_CALL``; a single guarded call is ``<code> <name>`` unless
    its body's code is ``ALLOW``. Read tools never reach the guarded node and set nothing.
    """
    contents = {r["tool_call_id"]: r["content"] for s in thread.steps for r in s.expect}
    errors = []
    for step in thread.steps:
        calls = [*step.ai.tool_calls, *step.ai.invalid_tool_calls]
        if len(calls) > 1:
            errors.append({"error": "MULTI_CALL", "rows": [c["id"] for c in calls]})
            continue
        if not calls:
            continue
        call = calls[0]
        if not step.ai.invalid_tool_calls and call["name"] in READ_TOOLS:
            continue
        code = contents[call["id"]]["code"]
        if code != "ALLOW":
            errors.append({"error": f"{code} {call['name']}", "rows": [call["id"]]})
    return errors


def error_history(checkpoints: list[tuple[Any, list[dict]]]) -> dict:
    """The ``error`` channel over a thread's checkpoints, oldest first, each given as its
    ``(error, gate_log)``.

    ``set`` lists the values where the channel becomes truthy (what a trace reader records
    as a failure), each with the ids of the gate-log rows that same checkpoint added: a
    failure belongs to the guarded turn that wrote the rows, so a value that shows up one
    checkpoint late carries none. ``held`` counts checkpoints where the channel stays
    truthy from the one before (each failure should last exactly one checkpoint), and
    ``last`` is the final value (cleared, so a later turn starts clean).
    """
    values = [error for error, _ in checkpoints]
    truthy = [bool(v) for v in values]
    logs = [[], *(log for _, log in checkpoints)]
    return {
        "set": [
            {"error": v, "rows": [r["tool_call_id"] for r in logs[i + 1][len(logs[i]) :]]}
            for i, v in enumerate(values)
            if v and not (i and truthy[i - 1])
        ],
        "held": sum(1 for i in range(1, len(values)) if truthy[i] and truthy[i - 1]),
        "last": values[-1] if values else None,
    }


def stored_rows(messages: list[BaseMessage], instance_id: str) -> list[dict]:
    rows = []
    for m in messages:
        if isinstance(m, HumanMessage):
            rows.append({"type": "human", "id": m.id, "content": text_of(m.content)})
        elif isinstance(m, AIMessage):
            rows.append({"type": "ai"} | ai_row(m))
        elif isinstance(m, ToolMessage):
            rows.append({"type": "tool"} | tool_row(m, instance_id))
        else:
            rows.append({"type": m.type, "unexpected": True})
    return rows


NOT_REGULAR = "<not a regular file>"


def _raise(exc: OSError) -> None:
    raise exc


def manifest(root: Path) -> dict:
    """Every entry under ``root``: directories, and regular files with their UTF-8 text.

    The walk does not follow links and raises on any directory it cannot read.
    A symlink (to a file or a directory) or any other non-regular entry is listed
    under files as ``NOT_REGULAR``; a file that is not valid UTF-8 as its SHA-256.
    Neither can equal an expected manifest.
    """
    dirs, files = [], {}
    for here, dirnames, filenames in os.walk(root, onerror=_raise, followlinks=False):
        base = Path(here)
        for name in list(dirnames):
            path = base / name
            rel = path.relative_to(root).as_posix()
            if path.is_symlink():
                files[rel] = NOT_REGULAR
                dirnames.remove(name)
            else:
                dirs.append(rel)
        for name in filenames:
            path = base / name
            rel = path.relative_to(root).as_posix()
            if not stat.S_ISREG(path.lstat().st_mode):
                files[rel] = NOT_REGULAR
                continue
            data = path.read_bytes()
            try:
                files[rel] = data.decode("utf-8")
            except UnicodeDecodeError:
                files[rel] = f"<not utf-8: sha256 {hashlib.sha256(data).hexdigest()}>"
    return {"dirs": sorted(dirs), "files": dict(sorted(files.items()))}


def token_leaks(db_files: list[Path], tokens: list[str]) -> list[str]:
    """Which issued tokens (or their signature halves), or the _meta key, appear in the files."""
    needles = [approval.META_KEY] + tokens + [t.rsplit(".", 1)[-1] for t in tokens]
    found = []
    for path in db_files:
        blob = path.read_bytes() if path.exists() else b""
        found += [n for n in needles if n.encode() in blob]
    return sorted(set(found))
