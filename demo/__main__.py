"""Run the demo agent.

    python -I -m demo --replay demo/replays/cleanup.yaml [--check] [--verbose] [--workdir DIR]
    python -I -m demo --live "clean up stale temp files under data" [--workdir DIR]

Both start from an empty work directory (a new temporary one by default):
their own Relate store and servers, the pipeline, toolgraph, the fixture
server and the gate (``demo/runtime.py``). ``--replay`` replaces only the
model, with the file's AIMessages; ``--check`` then verifies the run
(``demo/replay.py``) and exits 1 on any mismatch; its embeddings come from
the committed fixture (``fixtures/embeddings.json``), and it needs nothing
outside loopback (CI runs it under ``unshare --net``). The Relate processes
it starts get ``DO_NOT_TRACK=1`` (``preflight.paths.CHILD_ENV``), the CLI's
opt-out from its usage metrics. ``--live`` uses Claude through
``ChatAnthropic`` and OpenAI embeddings for the search index and
``search_tools``, and needs ``ANTHROPIC_API_KEY`` and ``OPENAI_API_KEY`` in the
repository's ``.env``; with
the three ``LANGFUSE_*`` values there too it is traced in Langfuse
(``demo/tracing.py``). A replay is never traced.

``--rca`` (with ``--replay``) then builds the run's root-cause-analysis store,
``<workdir>/rca`` (``preflight/rca.py``), once the servers and the checkpointer
have closed, and asks it the three questions; with ``--check`` the answers are
compared with the file's ``rca`` section, row by row, and a build that fails
fails the run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import shlex
import sys
import tempfile
from pathlib import Path

from langchain_core.messages import HumanMessage, messages_to_dict
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from demo.agent import Guarded, build_graph
from demo.replay import (
    ReplayMismatch,
    ScriptedModel,
    error_history,
    expected_errors,
    expected_gate_log,
    expected_rows,
    load_replay,
    manifest,
    same,
    stored_rows,
    text_of,
    token_leaks,
)
from demo.runtime import open_runtime
from demo.story import StoryError, show, table, thread_lines
from demo.tracing import TracingError, open_tracing
from preflight.apikey import ANTHROPIC, OPENAI, read_key
from preflight.embeddings import ProviderSpec
from preflight.paths import RELATE_BIN, REPO, TOOLGRAPH_BIN
from preflight.rca import QUERIES, TRACEGRAPH, RcaError, build, run_queries

LIVE_MODEL = "claude-opus-5-5"
RECURSION_LIMIT = 40
INSPECT = "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS n ORDER BY label"
RCA_INSPECT = (
    "MATCH (c:Call)-[:BLOCKED_BY]->(:Evidence)-[:UNDER]->(p:Policy) "
    "RETURN p.id AS policy, count(DISTINCT c) AS refusals ORDER BY policy"
)


#: The order a question's columns are shown in (its RETURN order); rows keep every key.
COLUMNS = {
    "refusals": ("thread", "step", "call", "name", "code", "at", "policy"),
    "requests": (
        "thread",
        "step",
        "request",
        "name",
        "code",
        "search_rank",
        "eligible",
        "reasons",
    ),
    "policies": ("policy", "refusals", "threads"),
}


class Report:
    """The run's checks. A failed one is always printed; a passed one only under ``verbose``."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.passed = 0
        self.failures: list[str] = []

    def expect(self, label: str, actual, expected) -> None:
        ok = same(actual, expected)
        shown = json.dumps(actual, sort_keys=True, default=str)
        if ok:
            self.passed += 1
            if self.verbose:
                print(f"[ok] {label}: {shown[:400]}")
            return
        print(f"[FAIL] {label}: {shown[:400]}")
        print(f"       expected: {json.dumps(expected, sort_keys=True, default=str)[:400]}")
        self.failures.append(label)

    def summary(self) -> str:
        if self.failures:
            return f"checks: {self.passed} ok, {len(self.failures)} failed"
        return f"checks: {self.passed} ok" + ("" if self.verbose else " (--verbose prints each)")


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}


async def run_replay(
    replay_path: Path, workdir: Path, check: bool, rca: bool = False, verbose: bool = False
) -> int:
    replay = load_replay(replay_path)
    print(f"replay {replay_path} (source: {replay.source}) in {workdir}")
    report = Report(verbose)
    db = workdir / "checkpoints.sqlite"
    tokens: list[str] = []
    live: dict[str, list] = {}
    logs: dict[str, list] = {}
    instance_id = ""
    async with open_runtime(workdir, ProviderSpec("fixture")) as rt:
        print(f"pipeline: {json.dumps(rt.pipeline_summary, sort_keys=True)}")
        pub = rt.publication
        print(f"search index: {len(pub.keys)} tools, provider {pub.provider_id}")
        instance_id = rt.instance_id
        guarded = Guarded(rt.gate, rt.fixture_session, on_token=tokens.append)
        async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
            for thread in replay.threads:
                model = ScriptedModel(thread=thread, instance_id=instance_id)
                app = build_graph(model, rt.read_tools, guarded, saver)
                before = manifest(rt.demo_root)
                try:
                    for human in thread.humans:
                        state = await app.ainvoke(
                            {"messages": [human], "gate_log": []}, _config(thread.id)
                        )
                except ReplayMismatch as exc:
                    print(f"[FAIL] {thread.id}: {exc}")
                    return 1
                after = manifest(rt.demo_root)
                print()
                print_story(thread.id, replay.source, state, before, after, report)
                report.expect(f"{thread.id}: every step used", model.consumed, len(thread.steps))
                live[thread.id] = state["messages"]
                logs[thread.id] = state["gate_log"]
                if check:
                    report.expect(
                        f"{thread.id}: executed calls",
                        [
                            {"tool": r["tool"], "args": r["args"], "code": r["code"]}
                            for r in state["gate_log"]
                            if r["executed"]
                        ],
                        list(thread.executed),
                    )
                    report.expect(f"{thread.id}: demo root manifest", after, thread.files)
    if check:
        with SqliteSaver.from_conn_string(str(db)) as saver:
            for thread in replay.threads:
                stored = saver.get_tuple({"configurable": {"thread_id": thread.id}})
                values = stored.checkpoint["channel_values"]
                messages = values["messages"]
                report.expect(
                    f"{thread.id}: reopened checkpoint == live messages (full dicts)",
                    messages_to_dict(messages),
                    messages_to_dict(live[thread.id]),
                )
                report.expect(
                    f"{thread.id}: reopened checkpoint == script (row by row)",
                    stored_rows(messages, instance_id),
                    expected_rows(thread),
                )
                report.expect(
                    f"{thread.id}: reopened gate_log == live", values["gate_log"], logs[thread.id]
                )
                report.expect(
                    f"{thread.id}: reopened gate_log == script",
                    values["gate_log"],
                    expected_gate_log(thread),
                )
                config = {"configurable": {"thread_id": thread.id}}
                history = [
                    (
                        t.checkpoint["channel_values"].get("error"),
                        t.checkpoint["channel_values"].get("gate_log", []),
                    )
                    for t in reversed(list(saver.list(config)))
                ]
                report.expect(
                    f"{thread.id}: error channel set by each failed turn, cleared after",
                    error_history(history),
                    {"set": expected_errors(thread), "held": 0, "last": None},
                )
        report.expect("tokens issued", len(tokens) > 0, True)
        files = [db, db.with_name(db.name + "-wal"), db.with_name(db.name + "-shm")]
        report.expect("no token in the checkpoint files", token_leaks(files, tokens), [])
    rca_store = run_rca(workdir, replay.rca if check else None, check, report) if rca else None
    print()
    print(report.summary())
    print("RESULT:", "PASS" if not report.failures else f"FAIL ({', '.join(report.failures)})")
    print_store(workdir)
    if rca_store is not None:
        print_rca(workdir / "rca")
    return 1 if report.failures else 0


def print_story(
    thread_id: str, source: str, state: dict, before: dict, after: dict, report: Report
) -> None:
    """The finished thread as lines (``demo/story.py``), or a failure of the run by name
    when its messages and gate log do not describe one run."""
    try:
        story = thread_lines(thread_id, source, state["messages"], state["gate_log"], before, after)
    except StoryError as exc:
        print(f"[FAIL] {show(thread_id)}: no story: {show(str(exc))}")
        report.failures.append(f"{show(thread_id)}: story")
        return
    print("\n".join(story))


def run_rca(workdir: Path, expected: dict | None, check: bool, report: Report) -> Path | None:
    """Build the run's RCA store and ask it ``QUERIES``; the store, if one was published.

    Called once the run's servers and checkpointer have closed. Each answer is printed
    as a table. Under ``check`` the answers must also be the file's ``rca`` section: the
    same questions, and each one's rows.

    The stage has one boundary: whatever the build, a query or the comparison raises is
    a failure of the run, reported here by name, so the run still ends with its RESULT
    line. Nothing is removed for it: ``build`` publishes ``rca`` only when it is
    complete and cleans up after itself, so a store that exists stays.
    """
    store = None
    try:
        store = build(workdir)
        answers = run_queries(store)
        if check:
            report.expect("rca: questions answered", sorted(answers), sorted(expected or {}))
        for name, rows in answers.items():
            print()
            print("\n".join(table(QUERIES[name][0], rows, COLUMNS.get(name, ()))))
            if check:
                report.expect(f"rca: {name}", rows, (expected or {}).get(name))
    except Exception as exc:
        _rca_failed(exc, report)
    return store


def _rca_failed(exc: Exception, report: Report) -> None:
    first = str(exc) if isinstance(exc, RcaError) else f"{type(exc).__name__}: {exc}"
    for line in (first, *getattr(exc, "__notes__", ())):
        print(f"[FAIL] rca: {line}")
    report.failures.append("rca")


def print_rca(store: Path) -> None:
    """Where the run's RCA store is, and a command that asks it which policy refused how often."""
    quoted = shlex.quote(str(store))
    print(f"rca store: {store}")
    print(f'  ask it: scripts/relate query --database {quoted} --read-only --jsonl "{RCA_INSPECT}"')


def print_store(workdir: Path) -> None:
    """Where the run's Relate store is, and a command that opens it (the servers are gone)."""
    store = shlex.quote(str(workdir / "store"))
    print(f"store: {workdir / 'store'}")
    print(f'  open it: scripts/relate query --database {store} --read-only --jsonl "{INSPECT}"')


async def run_live(task: str, workdir: Path) -> int:
    api_key, openai_key = read_key(name=ANTHROPIC), read_key(name=OPENAI)
    missing = [n for n, v in ((ANTHROPIC, api_key), (OPENAI, openai_key)) if v is None]
    if missing:
        print(f"--live needs {' and '.join(missing)} in the repository's .env", file=sys.stderr)
        return 2
    try:
        tracing = open_tracing()  # before anything costs money: a bad key stops here
    except TracingError as exc:
        print(exc, file=sys.stderr)
        return 2
    thread_id = f"live-{secrets.token_hex(4)}"
    config = _config(thread_id)
    if tracing is not None:
        config = tracing.config(config, thread_id)
    print(f"thread {thread_id}, Langfuse tracing {'on' if tracing else 'off'}")
    try:
        state = await _live_agent(task, workdir, openai_key, api_key, config)
    finally:
        if tracing is not None:
            tracing.shutdown()
    for m in state["messages"]:
        calls = getattr(m, "tool_calls", None)
        print(f"--- {m.type}" + (f" {json.dumps(calls)}" if calls else ""))
        print(text_of(m.content)[:2000])
    print("gate log:", json.dumps(state["gate_log"], indent=1))
    if tracing is not None:
        print(f"Langfuse session: {thread_id}")
    print_store(workdir)
    return 0


async def _live_agent(task: str, workdir: Path, openai_key: str, api_key: str, config: dict):
    from langchain_anthropic import ChatAnthropic

    async with open_runtime(workdir, ProviderSpec("live"), api_key=openai_key) as rt:
        # Same construction as spikes/probe_live.py: tool_choice stays "auto"
        # (forced choice is a 400 on this model) and refusals fall back server-side.
        model = ChatAnthropic(
            model=LIVE_MODEL,
            api_key=api_key,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            model_kwargs={"fallbacks": "default"},
        ).bind_tools(rt.read_tools + rt.fixture_tools)
        guarded = Guarded(rt.gate, rt.fixture_session)
        async with AsyncSqliteSaver.from_conn_string(str(workdir / "checkpoints.sqlite")) as saver:
            app = build_graph(model, rt.read_tools, guarded, saver)
            return await app.ainvoke({"messages": [HumanMessage(task)], "gate_log": []}, config)


def missing_prerequisites(rca: bool) -> list[str]:
    """One line for each program a run starts that is not installed, with the command that fixes it.

    Asked before a work directory exists: a run that stops for a missing install step
    leaves nothing behind, so the same command works once the step is done.
    """
    needed = [
        (RELATE_BIN, "Relate CLI", "scripts/install-relate.sh"),
        (TOOLGRAPH_BIN, "toolgraph", "uv sync --frozen --project envs/toolgraph"),
    ]
    if rca:
        needed.append((TRACEGRAPH, "tracegraph", "uv sync --frozen"))
    lines = []
    for path, what, install in needed:
        shown = str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)
        if not path.is_file():
            lines.append(f"{what} not found ({shown}): run {install}")
        elif not os.access(path, os.X_OK):
            # the Relate install script stops at a file with the right checksum
            lines.append(f"{what} is not executable ({shown}): run chmod +x {shlex.quote(shown)}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -I -m demo")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path, help="a replay file (demo/replays/*.yaml)")
    mode.add_argument("--live", metavar="TASK", help="run Claude on this task")
    parser.add_argument("--check", action="store_true", help="verify a replay run")
    parser.add_argument(
        "--rca", action="store_true", help="after a replay, build <workdir>/rca and ask it"
    )
    parser.add_argument(
        "--verbose", action="store_true", help="print every check of a replay, not only failures"
    )
    parser.add_argument("--workdir", type=Path, help="an empty directory (default: a new temp)")
    args = parser.parse_args(argv)
    if args.check and not args.replay:
        parser.error("--check needs --replay")
    if args.rca and not args.replay:
        parser.error("--rca needs --replay")
    missing = missing_prerequisites(args.rca)
    if missing:
        print("\n".join(missing), file=sys.stderr)
        return 2
    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="preflight-demo-"))
    if args.replay:
        return asyncio.run(run_replay(args.replay, workdir, args.check, args.rca, args.verbose))
    return asyncio.run(run_live(args.live, workdir))


if __name__ == "__main__":
    sys.exit(main())
