"""Owned Relate child processes (preflight/relate_server.py)."""

from __future__ import annotations

import socket
import subprocess
import sys
import time

import pytest

from preflight.relate_server import (
    ServerStartError,
    probe_argv,
    relate_pair,
    relate_writer,
)

pytestmark = pytest.mark.relate


def _running(store) -> list[str]:
    out = subprocess.run(
        ["ps", "-A", "-ww", "-o", "command="], capture_output=True, text=True
    ).stdout
    return [line for line in out.splitlines() if str(store) in line and " serve " in line]


def test_pair_ready_values_and_cleanup(tmp_path, password, ports):
    bolt_port, mcp_port = ports
    store = tmp_path / "store"
    with relate_pair(store, bolt_port=bolt_port, mcp_port=mcp_port, password=password) as pair:
        assert pair.writer.ready == {"return_1": 1, "agent": "Relate/1.1.0"}
        assert pair.reader.ready == {
            "mcp_server_info": {"name": "relate-mcp", "version": "1.1.0"},
            "mcp_unauthenticated_status": 401,
        }
        procs = (pair.writer.process, pair.reader.process)
        assert len(_running(store.resolve())) == 2
    assert all(p.returncode is not None for p in procs)
    assert _running(store.resolve()) == []
    for log in (pair.writer.log_path, pair.reader.log_path):
        assert password not in log.read_text()


@pytest.mark.parametrize("taken", ["bolt", "mcp"])
def test_taken_port_fails_fast_and_leaves_no_child(tmp_path, password, ports, taken):
    bolt_port, mcp_port = ports
    store = tmp_path / "store"
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", bolt_port if taken == "bolt" else mcp_port))
    blocker.listen()
    started = time.monotonic()
    try:
        with pytest.raises(ServerStartError) as err:
            with relate_pair(store, bolt_port=bolt_port, mcp_port=mcp_port, password=password):
                pass
    finally:
        blocker.close()
    assert time.monotonic() - started < 30
    role = "writer" if taken == "bolt" else "reader"
    assert f"relate serve ({role}) exited with code" in str(err.value)
    assert _running(store.resolve()) == []


def test_hung_probe_is_cut_at_the_deadline(tmp_path, password, ports):
    bolt_port, _ = ports
    store = tmp_path / "store"
    hang = [sys.executable, "-c", "import time; time.sleep(120)"]
    started = time.monotonic()
    with pytest.raises(ServerStartError) as err:
        with relate_writer(
            store, bolt_port=bolt_port, password=password, probe=hang, ready_timeout=3
        ):
            pass
    elapsed = time.monotonic() - started
    assert 3 <= elapsed < 6
    assert "not ready within 3s (probe timed out)" in str(err.value)
    assert _running(store.resolve()) == []


def test_wrong_agent_is_refused(tmp_path, password, ports):
    """A probe that reports another server's agent string fails the writer."""
    bolt_port, _ = ports
    fake = [sys.executable, "-c", 'print(\'{"return_1": 1, "agent": "Neo4j/5.26.0"}\')']
    with pytest.raises(ServerStartError, match="Bolt agent is 'Neo4j/5.26.0'"):
        with relate_writer(tmp_path / "store", bolt_port=bolt_port, password=password, probe=fake):
            pass


def test_probe_argv_never_carries_the_password(password):
    argv = probe_argv(user="neo4j", bolt="bolt://127.0.0.1:1", mcp="http://127.0.0.1:2/mcp")
    assert password not in " ".join(argv)


def test_reader_with_wrong_server_info_is_refused(tmp_path, password, ports):
    from preflight.relate_server import relate_reader

    _, mcp_port = ports
    other = (
        '{"mcp_server_info": {"name": "other-mcp", "version": "9"}, '
        '"mcp_unauthenticated_status": 401}'
    )
    with pytest.raises(ServerStartError, match="MCP serverInfo is"):
        with relate_writer(tmp_path / "store", bolt_port=ports[0], password=password):
            with relate_reader(
                tmp_path / "store",
                mcp_port=mcp_port,
                password=password,
                probe=[sys.executable, "-c", f"print('{other}')"],
            ):
                pass


def test_child_exiting_during_a_successful_probe_is_not_ready(tmp_path, password, ports):
    """A probe can succeed against someone else's listener while our child dies."""
    fake_server = tmp_path / "fake-relate"
    fake_server.write_text("#!/bin/sh\nsleep 0.5\nexit 3\n")
    fake_server.chmod(0o755)
    slow_ok = [
        sys.executable,
        "-c",
        'import time; time.sleep(1.5); print(\'{"return_1": 1, "agent": "Relate/1.1.0"}\')',
    ]
    with pytest.raises(ServerStartError, match="exited with code 3 while being probed"):
        with relate_writer(
            tmp_path / "store",
            bolt_port=ports[0],
            password=password,
            probe=slow_ok,
            binary=fake_server,
        ):
            pass


def test_cancel_during_readiness_unwinds_quickly(tmp_path, password, ports):
    from preflight.relate_server import StartCancelled

    store = tmp_path / "store"
    t0 = time.monotonic()
    never_ready = [sys.executable, "-c", "import time; time.sleep(30)"]
    with pytest.raises(StartCancelled):
        with relate_writer(
            store,
            bolt_port=ports[0],
            password=password,
            probe=never_ready,
            cancelled=lambda: time.monotonic() - t0 > 0.5,
        ):
            pass
    assert time.monotonic() - t0 < 2
    assert _running(store.resolve()) == []


def test_cancelled_before_start_spawns_nothing(tmp_path, password, ports):
    from preflight.relate_server import StartCancelled, relate_reader

    store = tmp_path / "store"
    with pytest.raises(StartCancelled):
        with relate_reader(store, mcp_port=ports[1], password=password, cancelled=lambda: True):
            pass
    assert not (tmp_path / "store.reader.log").exists()
    assert _running(store.resolve()) == []
