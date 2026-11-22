"""Start Relate servers as child processes the caller owns.

One store is served by two processes (measured: spikes/results/split-servers.txt):

- the **writer** serves Bolt only, without ``--safe``. Toolgraph 0.4.1 and this
  repo's own indexing and gate queries use it. ``--safe`` applies to every
  surface of a process, and it refuses toolgraph's own unbounded reads, so
  ``init-schema`` and ``doctor`` fail under it.
- the **reader** opens the same store ``--read-only=live`` with ``--safe`` and
  serves MCP only. It is the agent's only database access: it exposes just
  ``read_cypher`` and ``get_schema`` (no ``write_cypher``) and follows the
  writer's commits.

Tests, conformance, replay and the demo start servers through these context
managers: each child is stopped in ``finally``, so there is no pidfile and no
question of whose process a pid names. scripts/up.sh runs the same pair in the
foreground.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from preflight.paths import (
    DB_USER,
    RELATE_AGENT,
    RELATE_BIN,
    RELATE_MCP_SERVER_INFO,
    bolt_uri,
    mcp_url,
    os_env,
)

# Explicit hop bounds above this are refused by the server (--max-traversal-depth).
DEFAULT_MAX_TRAVERSAL_DEPTH = 32
READY_TIMEOUT = 30.0
_PROBE_ATTEMPT_TIMEOUT = 5.0


class ServerStartError(RuntimeError):
    pass


class StartCancelled(Exception):
    """The caller's ``cancelled()`` turned true while a server was starting."""


Cancelled = Callable[[], bool] | None
_POLL = 0.1


@dataclass(frozen=True)
class RelateProcess:
    role: str
    process: subprocess.Popen
    log_path: Path
    ready: dict


@dataclass(frozen=True)
class RelatePair:
    writer: RelateProcess
    reader: RelateProcess
    bolt_port: int
    mcp_port: int
    user: str
    password: str

    @property
    def bolt_uri(self) -> str:
        return bolt_uri(self.bolt_port)

    @property
    def mcp_url(self) -> str:
        return mcp_url(self.mcp_port)


def writer_argv(
    store: Path,
    bolt_port: int,
    *,
    max_traversal_depth: int | None = DEFAULT_MAX_TRAVERSAL_DEPTH,
    extra_args: Sequence[str] = (),
    binary: Path = RELATE_BIN,
) -> list[str]:
    argv = [str(binary), "serve", "--database", str(store), "--bolt", str(bolt_port), "--no-safe"]
    if max_traversal_depth is not None:
        argv += ["--max-traversal-depth", str(max_traversal_depth)]
    return argv + list(extra_args)


def reader_argv(
    store: Path,
    mcp_port: int,
    *,
    max_traversal_depth: int | None = DEFAULT_MAX_TRAVERSAL_DEPTH,
    extra_args: Sequence[str] = (),
    binary: Path = RELATE_BIN,
) -> list[str]:
    argv = [str(binary), "serve", "--database", str(store), "--read-only=live"]
    argv += ["--mcp", str(mcp_port), "--safe"]
    if max_traversal_depth is not None:
        argv += ["--max-traversal-depth", str(max_traversal_depth)]
    return argv + list(extra_args)


# Relate's hybrid SEARCH ... COMBINE is a preview feature in 1.1.0; the search
# index and search_tools need it on both servers.
PREVIEW_FEATURES = "hybrid-search"


def serve_env(user: str, password: str, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """``os_env`` (allowlisted OS keys and ``CHILD_ENV``), the credential and the preview flag.

    Inherited ``RELATE_*`` are dropped.
    """
    env = os_env(base_env)
    env["RELATE_AUTH"] = f"{user}:{password}"
    env["RELATE_PREVIEW"] = PREVIEW_FEATURES
    return env


def _log_tail(path: Path, lines: int = 20) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return "(no log)"


def probe_argv(*, user: str, bolt: str | None = None, mcp: str | None = None) -> list[str]:
    argv = [sys.executable, "-I", "-m", "preflight.readiness", "--user", user]
    if bolt:
        argv += ["--bolt-uri", bolt]
    if mcp:
        argv += ["--mcp-url", mcp]
    return argv


def check_ready(role: str, ready: dict) -> list[str]:
    problems = []
    if role == "writer":
        if ready.get("return_1") != 1:
            problems.append(f"RETURN 1 gave {ready.get('return_1')!r}")
        if ready.get("agent") != RELATE_AGENT:
            problems.append(f"Bolt agent is {ready.get('agent')!r}, not {RELATE_AGENT!r}")
    if role == "reader":
        if ready.get("mcp_server_info") != RELATE_MCP_SERVER_INFO:
            problems.append(
                f"MCP serverInfo is {ready.get('mcp_server_info')!r}, "
                f"not {RELATE_MCP_SERVER_INFO!r}"
            )
        if ready.get("mcp_unauthenticated_status") != 401:
            problems.append(
                f"unauthenticated MCP request got {ready.get('mcp_unauthenticated_status')}"
            )
    return problems


def _probe_once(
    argv: list[str], env: dict[str, str], timeout: float, cancelled: Cancelled
) -> tuple[int | None, str, str] | None:
    """One probe attempt: (returncode, stdout, stderr), returncode None on timeout,
    or None if cancelled. The probe child is killed on timeout or cancellation."""
    child = subprocess.Popen(
        argv,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                out, err = child.communicate(timeout=_POLL)
                return child.returncode, out, err
            except subprocess.TimeoutExpired:
                pass
            if cancelled is not None and cancelled():
                return None
            if time.monotonic() >= deadline:
                return (None, "", "")
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate()


def wait_ready(
    role: str,
    process: subprocess.Popen,
    argv: list[str],
    password: str,
    log_path: Path,
    timeout: float = READY_TIMEOUT,
    cancelled: Cancelled = None,
) -> dict:
    """Run the probe child until it succeeds, the server exits, or the deadline passes.

    Each attempt is a separate process killed at ``min(remaining, 5s)``, so a
    probe that hangs anywhere cannot outlive the deadline. ``cancelled`` is
    checked every 0.1 s, also while an attempt runs; it raises StartCancelled.
    """
    deadline = time.monotonic() + timeout
    probe_env = os_env()
    probe_env["PREFLIGHT_PROBE_PASSWORD"] = password
    last = "no probe ran"
    while True:
        if cancelled is not None and cancelled():
            raise StartCancelled(role)
        code = process.poll()
        if code is not None:
            raise ServerStartError(
                f"relate serve ({role}) exited with code {code} before it was ready:\n"
                f"{_log_tail(log_path)}"
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ServerStartError(
                f"relate serve ({role}) was not ready within {timeout:.0f}s ({last}):\n"
                f"{_log_tail(log_path)}"
            )
        attempt = _probe_once(argv, probe_env, min(remaining, _PROBE_ATTEMPT_TIMEOUT), cancelled)
        if attempt is None:
            raise StartCancelled(role)
        returncode, stdout, stderr = attempt
        if returncode is None:
            last = "probe timed out"
            continue
        if returncode == 0:
            ready = json.loads(stdout)
            problems = check_ready(role, ready)
            if problems:
                raise ServerStartError(f"relate serve ({role}): " + "; ".join(problems))
            # The probe may have reached another listener on the port while our
            # child was failing to bind; only a still-running child owns the port.
            code = process.poll()
            if code is not None:
                raise ServerStartError(
                    f"relate serve ({role}) exited with code {code} while being probed:\n"
                    f"{_log_tail(log_path)}"
                )
            return ready
        last = (stderr.strip().splitlines() or ["probe failed"])[-1]
        time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))


def stop(process: subprocess.Popen, grace: float = 5.0) -> None:
    """SIGTERM, then SIGKILL after ``grace``, then reap.

    Callers that must not be interrupted here install signal handlers that
    only record the request (preflight/up.py) instead of raising.
    """
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


@contextmanager
def _owned(
    role: str,
    argv: list[str],
    *,
    user: str,
    password: str,
    log_path: Path,
    probe: list[str],
    ready_timeout: float,
    cancelled: Cancelled = None,
) -> Iterator[RelateProcess]:
    if cancelled is not None and cancelled():
        raise StartCancelled(role)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as log:
        process = subprocess.Popen(
            argv,
            env=serve_env(user, password),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=os.name != "nt",
        )
    try:
        ready = wait_ready(role, process, probe, password, log_path, ready_timeout, cancelled)
        yield RelateProcess(role, process, log_path, ready)
    finally:
        stop(process)


@contextmanager
def relate_writer(
    store: Path,
    *,
    bolt_port: int,
    password: str,
    user: str = DB_USER,
    log_path: Path | None = None,
    max_traversal_depth: int | None = DEFAULT_MAX_TRAVERSAL_DEPTH,
    extra_args: Sequence[str] = (),
    ready_timeout: float = READY_TIMEOUT,
    probe: list[str] | None = None,
    binary: Path = RELATE_BIN,
    cancelled: Cancelled = None,
) -> Iterator[RelateProcess]:
    store = Path(store).resolve()
    argv = writer_argv(
        store,
        bolt_port,
        max_traversal_depth=max_traversal_depth,
        extra_args=extra_args,
        binary=binary,
    )
    with _owned(
        "writer",
        argv,
        user=user,
        password=password,
        log_path=Path(log_path) if log_path else store.parent / f"{store.name}.writer.log",
        probe=probe or probe_argv(user=user, bolt=bolt_uri(bolt_port)),
        ready_timeout=ready_timeout,
        cancelled=cancelled,
    ) as proc:
        yield proc


@contextmanager
def relate_reader(
    store: Path,
    *,
    mcp_port: int,
    password: str,
    user: str = DB_USER,
    log_path: Path | None = None,
    max_traversal_depth: int | None = DEFAULT_MAX_TRAVERSAL_DEPTH,
    extra_args: Sequence[str] = (),
    ready_timeout: float = READY_TIMEOUT,
    probe: list[str] | None = None,
    binary: Path = RELATE_BIN,
    cancelled: Cancelled = None,
) -> Iterator[RelateProcess]:
    store = Path(store).resolve()
    argv = reader_argv(
        store,
        mcp_port,
        max_traversal_depth=max_traversal_depth,
        extra_args=extra_args,
        binary=binary,
    )
    with _owned(
        "reader",
        argv,
        user=user,
        password=password,
        log_path=Path(log_path) if log_path else store.parent / f"{store.name}.reader.log",
        probe=probe or probe_argv(user=user, mcp=mcp_url(mcp_port)),
        ready_timeout=ready_timeout,
        cancelled=cancelled,
    ) as proc:
        yield proc


@contextmanager
def relate_pair(
    store: Path,
    *,
    bolt_port: int,
    mcp_port: int,
    password: str,
    user: str = DB_USER,
    max_traversal_depth: int | None = DEFAULT_MAX_TRAVERSAL_DEPTH,
    ready_timeout: float = READY_TIMEOUT,
    cancelled: Cancelled = None,
) -> Iterator[RelatePair]:
    """Writer then reader on one store (the reader needs the store to exist)."""
    with (
        relate_writer(
            store,
            bolt_port=bolt_port,
            password=password,
            user=user,
            max_traversal_depth=max_traversal_depth,
            ready_timeout=ready_timeout,
            cancelled=cancelled,
        ) as writer,
        relate_reader(
            store,
            mcp_port=mcp_port,
            password=password,
            user=user,
            max_traversal_depth=max_traversal_depth,
            ready_timeout=ready_timeout,
            cancelled=cancelled,
        ) as reader,
    ):
        yield RelatePair(writer, reader, bolt_port, mcp_port, user, password)
