"""The Relate processes this repository launches get the CLI's usage-metrics opt-out.

Relate CLI 1.1.0 collects what it calls anonymous usage metrics by default and
spools them under ``$HOME/.config/relate/telemetry-*.jsonl``. With
``DO_NOT_TRACK=1`` a query added no such file, also over a persisted
``relate telemetry on`` and with ``RELATE_TELEMETRY=on`` (measured on macOS
arm64: spikes/probe_telemetry.py, spikes/results/relate-telemetry.txt).
``preflight.paths.os_env`` adds it to each child environment it builds, and
``scripts/relate`` passes it to the binary.

The real-binary cases build their environment from ``PATH``, ``LANG`` and a
fresh, empty HOME (one for the query, another for ``telemetry status``), plus
only what the case adds, so a developer's own opt-out cannot make them pass.
Each checks both the files the query left and what ``telemetry status`` says.
A control case without the opt-out must leave a spool file and report
``enabled (default)`` in the same conditions, or the empty results prove
nothing.

These four would let the CLI try to deliver (the control always, the others if
the opt-out regressed), so they run only when
``PREFLIGHT_TELEMETRY_TESTS=offline`` is set. The flag does not cut the network
itself: whoever sets it runs the file without network. CI does so inside a
network namespace (.github/workflows/ci.yml), where its general pytest step
deselects this file; on macOS, run it under the ``sandbox-exec`` profile of
spikes/measure_install.sh. Without the flag the four skip, and a local
``pytest`` still runs the two ``os_env`` cases.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from preflight.paths import RELATE_BIN, REPO, os_env

STORE = REPO / "demo" / "store.rl"
COUNT = "MATCH (n) RETURN count(n) AS n"
QUERY = ["query", "--database", str(STORE), "--read-only", "--jsonl", COUNT]
WRAPPER = REPO / "scripts" / "relate"
OFFLINE = pytest.mark.skipif(
    os.environ.get("PREFLIGHT_TELEMETRY_TESTS") != "offline",
    reason="runs Relate: only with PREFLIGHT_TELEMETRY_TESTS=offline, without network",
)


def test_os_env_carries_the_opt_out():
    assert os_env()["DO_NOT_TRACK"] == "1"
    assert os_env({"PATH": "/bin"}) == {"PATH": "/bin", "DO_NOT_TRACK": "1"}


def test_os_env_overrides_an_inherited_value():
    env = os_env({"PATH": "/bin", "DO_NOT_TRACK": "0", "RELATE_TELEMETRY": "on"})
    assert env == {"PATH": "/bin", "DO_NOT_TRACK": "1"}


def _bare_env(home: Path) -> dict[str, str]:
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8", "HOME": str(home)}


def _check(tmp_path: Path, launcher: list[str], make_env) -> tuple[list[Path], str]:
    """One query and one ``telemetry status``, each in its own fresh HOME.

    Returns the ``telemetry-*`` entries the query left and what status printed.
    """
    home, status_home = tmp_path / "query", tmp_path / "status"
    home.mkdir()
    status_home.mkdir()
    out = subprocess.run(
        [*launcher, *QUERY], capture_output=True, text=True, env=make_env(home), check=False
    )
    assert out.returncode == 0, out.stderr
    assert [json.loads(line) for line in out.stdout.splitlines()] == [{"n": 28}]
    st = subprocess.run(
        [*launcher, "telemetry", "status"],
        capture_output=True,
        text=True,
        env=make_env(status_home),
        check=False,
    )
    assert st.returncode == 0, st.stderr
    try:
        entries = list((home / ".config" / "relate").iterdir())
    except FileNotFoundError:
        entries = []
    return sorted(e for e in entries if e.name.startswith("telemetry-")), st.stdout.strip()


@pytest.mark.relate
@OFFLINE
def test_without_the_opt_out_the_cli_spools(tmp_path):
    """The control: the cases below prove something only if this one spools."""
    left, status = _check(tmp_path, [str(RELATE_BIN)], _bare_env)
    assert [e for e in left if e.name.startswith("telemetry-spool-") and e.is_file()]
    assert status == "enabled (default)"


@pytest.mark.relate
@OFFLINE
def test_a_child_started_with_os_env_spools_nothing(tmp_path):
    left, status = _check(tmp_path, [str(RELATE_BIN)], lambda h: os_env(_bare_env(h)))
    assert (left, status) == ([], "disabled (DO_NOT_TRACK)")


@pytest.mark.relate
@OFFLINE
def test_the_wrapper_spools_nothing(tmp_path):
    left, status = _check(tmp_path, [str(WRAPPER)], _bare_env)
    assert (left, status) == ([], "disabled (DO_NOT_TRACK)")


@pytest.mark.relate
@OFFLINE
def test_the_wrapper_overrides_the_callers_settings(tmp_path):
    def env(home: Path) -> dict[str, str]:
        return _bare_env(home) | {"DO_NOT_TRACK": "0", "RELATE_TELEMETRY": "on"}

    left, status = _check(tmp_path, [str(WRAPPER)], env)
    assert (left, status) == ([], "disabled (DO_NOT_TRACK)")
