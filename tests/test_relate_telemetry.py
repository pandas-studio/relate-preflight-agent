"""The Relate processes this repository launches get the CLI's usage-metrics opt-out.

Relate CLI 1.1.0 collects anonymous usage metrics by default and spools them
under ``$HOME/.config/relate/telemetry-*.jsonl``. With ``DO_NOT_TRACK=1`` a
query added no such file, also over a persisted ``relate telemetry on`` and
with ``RELATE_TELEMETRY=on`` (measured on macOS arm64: spikes/probe_telemetry.py,
spikes/results/relate-telemetry.txt). ``preflight.paths.os_env`` adds it to
each child environment it builds, and ``scripts/relate`` passes it to the binary.

The real-binary cases each use their own empty HOME and an environment of
``PATH``, ``LANG`` and that HOME only, so a developer's own opt-out cannot make
them pass. If the opt-out regressed they would let the CLI try to deliver, so
these three run only when ``PREFLIGHT_TELEMETRY_TESTS=offline`` is set. The flag
does not cut the network itself: whoever sets it runs the file without network.
CI does so inside a network namespace (.github/workflows/ci.yml), where its
general pytest step deselects this file; on macOS, run it under the
``sandbox-exec`` profile of spikes/measure_install.sh. Without the flag the
three skip, and a local ``pytest`` still runs the two ``os_env`` cases.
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


def _run(argv: list[str], env: dict[str, str], home: Path) -> list[str]:
    """Run one query and return the telemetry files it left under ``home``."""
    out = subprocess.run(argv, capture_output=True, text=True, env=env, check=False)
    assert out.returncode == 0, out.stderr
    assert [json.loads(line) for line in out.stdout.splitlines()] == [{"n": 28}]
    try:
        names = [p.name for p in (home / ".config" / "relate").iterdir()]
    except FileNotFoundError:
        return []
    return sorted(n for n in names if n.startswith("telemetry-"))


@pytest.mark.relate
@OFFLINE
def test_a_child_started_with_os_env_spools_nothing(tmp_path):
    env = os_env(_bare_env(tmp_path))
    assert _run([str(RELATE_BIN), *QUERY], env, tmp_path) == []


@pytest.mark.relate
@OFFLINE
def test_the_wrapper_spools_nothing(tmp_path):
    assert _run([str(WRAPPER), *QUERY], _bare_env(tmp_path), tmp_path) == []


@pytest.mark.relate
@OFFLINE
def test_the_wrapper_overrides_the_callers_settings(tmp_path):
    env = _bare_env(tmp_path) | {"DO_NOT_TRACK": "0", "RELATE_TELEMETRY": "on"}
    assert _run([str(WRAPPER), *QUERY], env, tmp_path) == []
