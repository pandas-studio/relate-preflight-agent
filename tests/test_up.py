"""scripts/up.sh's entry point: both servers start, and stop on signals."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.relate
REPO = Path(__file__).resolve().parent.parent


def _running(store: Path) -> list[str]:
    out = subprocess.run(
        ["ps", "-A", "-ww", "-o", "command="], capture_output=True, text=True
    ).stdout
    return [line for line in out.splitlines() if str(store) in line and " serve " in line]


def _start(tmp_path: Path, ports) -> tuple[subprocess.Popen, Path]:
    store = (tmp_path / "store").resolve()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-m",
            "preflight.up",
            "--store",
            str(store),
            "--auth-file",
            str(tmp_path / "auth"),
            "--bolt-port",
            str(ports[0]),
            "--mcp-port",
            str(ports[1]),
        ],
        cwd=REPO,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if "Ctrl-C stops both" in line:
            return proc, store
        if not line and proc.poll() is not None:
            break
    proc.kill()
    pytest.fail(f"up did not become ready (exit {proc.poll()})")


@pytest.mark.parametrize(
    "signals", [[signal.SIGTERM], [signal.SIGINT, signal.SIGINT]], ids=["SIGTERM", "SIGINT twice"]
)
def test_signals_stop_both_servers(tmp_path, ports, signals):
    proc, store = _start(tmp_path, ports)
    assert len(_running(store)) == 2
    started = time.monotonic()
    for sig in signals:
        os.kill(proc.pid, sig)
    assert proc.wait(timeout=20) == 0
    # Both children stopped on SIGTERM well inside stop()'s 5 s SIGKILL grace.
    assert time.monotonic() - started < 4
    assert _running(store) == []


def test_a_dying_server_stops_the_other(tmp_path, ports):
    proc, store = _start(tmp_path, ports)
    (reader,) = [line for line in _running(store) if "--read-only=live" in line]
    pid = int(
        subprocess.run(["pgrep", "-f", reader], capture_output=True, text=True).stdout.split()[0]
    )
    os.kill(pid, signal.SIGKILL)
    assert proc.wait(timeout=20) == 1
    assert _running(store) == []


def test_signal_during_startup_stops_promptly(tmp_path, ports):
    store = (tmp_path / "store").resolve()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-m",
            "preflight.up",
            "--store",
            str(store),
            "--auth-file",
            str(tmp_path / "auth"),
            "--bolt-port",
            str(ports[0]),
            "--mcp-port",
            str(ports[1]),
        ],
        cwd=REPO,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    writer_log = tmp_path / "store.writer.log"
    deadline = time.monotonic() + 20
    while not writer_log.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert writer_log.exists(), "writer never started"
    started = time.monotonic()
    os.kill(proc.pid, signal.SIGTERM)
    out, _ = proc.communicate(timeout=20)
    assert proc.returncode == 0, out
    assert time.monotonic() - started < 3
    assert out.strip().splitlines()[-1] == "stopped during startup"
    assert _running(store) == []
