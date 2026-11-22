"""Probe: which environment setting stops the Relate CLI's usage metrics (issue #4)?

Relate CLI 1.1.0 collects what it calls anonymous usage metrics by default and
spools them under ``$HOME/.config/relate/telemetry-*.jsonl``. Its binary names two
switches, ``DO_NOT_TRACK`` and ``RELATE_TELEMETRY``. Each case below starts
from ``env -i`` with only ``PATH``, ``LANG`` and its own fresh, empty
``HOME``, plus exactly the variables it names, runs one read-only query on the
committed store (exit code and row checked) and lists what the CLI left in
``$HOME/.config/relate``:

A. no variable: the control; it must leave telemetry files, or the probe fails.
B. ``DO_NOT_TRACK=1``; C. ``RELATE_TELEMETRY=<v>`` for each value tried.
E. for each candidate that left none: ``relate telemetry on`` persisted first
   (both calls exit 0 and ``telemetry status`` says ``enabled (config file)``,
   or the probe fails), a no-switch query in a twin HOME prepared the same way
   (must add files), then the candidate's query (must add none). Only files
   new since the baseline listing count. If no candidate qualifies alone, the
   pair ``DO_NOT_TRACK=1`` + ``RELATE_TELEMETRY=off`` goes through B and E.
D. ``DO_NOT_TRACK=1`` with ``RELATE_TELEMETRY=on``: reported.
F. a copy of A's HOME, spool present, then the query with the chosen switch:
   reported (new claim files, a changed back-off).
``telemetry status`` is printed for A, B and each C value in fresh HOMEs.

Every Relate call runs under the sandbox profile of spikes/measure_install.sh:
outbound connections are denied except to loopback and Unix sockets (name
resolution goes through one). That profile is macOS only, and so is the probe:
it refuses to run anywhere else rather than run the no-switch controls with
the network open.

    .venv/bin/python -I spikes/probe_telemetry.py > spikes/results/relate-telemetry.txt

Output names no local path: HOMEs print as ``<home:NAME>``.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from preflight.paths import RELATE_BIN, REPO  # noqa: E402

PROFILE = (
    "(version 1)(allow default)(deny network-outbound)"
    '(allow network-outbound (remote ip "localhost:*"))'
    "(allow network-outbound (remote unix-socket))"
)
STORE = REPO / "demo" / "store.rl"
QUERY = "MATCH (n) RETURN count(n) AS n"
TELEMETRY_OFF_VALUES = ("off", "0", "false", "disabled")


if sys.platform != "darwin":
    sys.exit("[FAIL] this probe runs on macOS only, under sandbox-exec (see the docstring)")
PREFIX = ["sandbox-exec", "-p", PROFILE]


def relate(home: Path, extra: dict[str, str], *args: str) -> subprocess.CompletedProcess:
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8", "HOME": str(home)}
    env.update(extra)
    return subprocess.run(
        [*PREFIX, str(RELATE_BIN), *args], capture_output=True, text=True, env=env, check=False
    )


def query(home: Path, extra: dict[str, str]) -> str:
    out = relate(home, extra, "query", "--database", str(STORE), "--read-only", "--jsonl", QUERY)
    rows = [json.loads(line) for line in out.stdout.splitlines() if line.strip()]
    ok = out.returncode == 0 and len(rows) == 1 and isinstance(rows[0].get("n"), int)
    if not ok:
        sys.exit(f"[FAIL] query exit {out.returncode}: {out.stdout!r} {out.stderr!r}")
    return f"exit 0, n={rows[0]['n']}"


def listing(home: Path) -> dict:
    cfg = home / ".config" / "relate"
    names = sorted(p.name for p in cfg.iterdir()) if cfg.is_dir() else []
    state = None
    if (cfg / "state.json").is_file():
        state = json.loads((cfg / "state.json").read_text())
    return {"names": names, "state": state}


def telemetry(names: list[str]) -> list[str]:
    return [n for n in names if n.startswith("telemetry-")]


def show(name: str, before: dict, after: dict) -> list[str]:
    new = sorted(set(telemetry(after["names"])) - set(telemetry(before["names"])))
    kinds: dict[str, int] = {}
    for n in new:
        kind = n.split("-")[1]
        kinds[kind] = kinds.get(kind, 0) + 1
    others = [n for n in after["names"] if not n.startswith("telemetry-")]
    gone = sorted(set(telemetry(before["names"])) - set(telemetry(after["names"])))
    state = after["state"]
    keys = sorted(state) if state else None
    was = (before["state"] or {}).get("delivery_backoff_until")
    backoff = state.get("delivery_backoff_until") if state else None
    print(f"   new telemetry files: {len(new)} {kinds or ''}; gone since before: {len(gone)}")
    print(f"   other files: {others}; state.json keys: {keys}")
    print(f"   delivery_backoff_until: {was} -> {backoff}")
    return new


def status(home: Path, extra: dict[str, str]) -> str:
    out = relate(home, extra, "telemetry", "status")
    return f"exit {out.returncode}: {(out.stdout + out.stderr).strip()}"


def main() -> None:
    # Removed on normal completion, on a failed check (sys.exit) and on any
    # exception that unwinds this block (not if the process is killed): the
    # control HOMEs hold the telemetry files the probe made on purpose.
    with tempfile.TemporaryDirectory(prefix="relate-telemetry-") as tmp:
        measure(Path(tmp))


def measure(root: Path) -> None:
    homes: dict[str, Path] = {}

    def fresh(name: str) -> Path:
        home = root / name
        home.mkdir()
        homes[name] = home
        return home

    version = relate(fresh("version"), {}, "--version").stdout.splitlines()[0]
    print(f"# spikes/probe_telemetry.py, {platform.system()} {platform.machine()}, {version}")
    print("# every Relate call under sandbox-exec: outbound denied but loopback and Unix sockets")
    print("# each case in its own fresh HOME, env -i")
    print(f"# query: relate query --database demo/store.rl --read-only --jsonl {QUERY!r}")
    print()

    def case(label: str, name: str, extra: dict[str, str]) -> list[str]:
        home = fresh(name)
        print(f"{label} {extra or '(no variable)'}  <home:{name}>")
        before = listing(home)
        print(f"   query: {query(home, extra)}")
        return show(name, before, listing(home))

    if not case("A", "A", {}):
        sys.exit("[FAIL] the control left no telemetry file: this probe would prove nothing")
    candidates: list[dict[str, str]] = []
    if not case("B", "B", {"DO_NOT_TRACK": "1"}):
        candidates.append({"DO_NOT_TRACK": "1"})
    for v in TELEMETRY_OFF_VALUES:
        if not case("C", f"C-{v}", {"RELATE_TELEMETRY": v}):
            candidates.append({"RELATE_TELEMETRY": v})
    print()

    print("status, each in a fresh HOME")
    for name, extra in [("A", {}), ("B", {"DO_NOT_TRACK": "1"})] + [
        (f"C-{v}", {"RELATE_TELEMETRY": v}) for v in TELEMETRY_OFF_VALUES
    ]:
        print(f"   {name} {extra or '(no variable)'}: {status(fresh('status-' + name), extra)}")
    print()

    def persisted(label: str, cand: dict[str, str]) -> bool:
        print(f"E {cand} over a persisted `relate telemetry on`")
        pair = []
        for role in ("control", "candidate"):
            name = f"E{label}-{role}"
            home = fresh(name)
            on = relate(home, {}, "telemetry", "on")
            st = status(home, {})
            n = len(telemetry(listing(home)["names"]))
            print(f"   <home:{name}> telemetry on: exit {on.returncode}; status: {st};")
            print(f"   baseline: {n} telemetry files")
            if on.returncode != 0 or st != "exit 0: enabled (config file)":
                sys.exit(f"[FAIL] <home:{name}>: the opt-in did not persist")
            pair.append(home)
        control, cand_home = pair
        before = listing(control)
        print(f"   control query (no variable): {query(control, {})}")
        control_new = show("control", before, listing(control))
        before = listing(cand_home)
        print(f"   candidate query {cand}: {query(cand_home, cand)}")
        cand_new = show("candidate", before, listing(cand_home))
        if not control_new:
            print("   [inconclusive] the matched control added no telemetry file")
            return False
        print("   [qualifies]" if not cand_new else "   [does not qualify]")
        return not cand_new

    qualified = [c for i, c in enumerate(candidates) if persisted(str(i), c)]
    if not qualified:
        both = {"DO_NOT_TRACK": "1", "RELATE_TELEMETRY": "off"}
        print("no candidate qualified alone; the pair:")
        if not case("B+C", "pair", both) and persisted("pair", both):
            qualified.append(both)
    print()

    chosen = {"DO_NOT_TRACK": "1"} if {"DO_NOT_TRACK": "1"} in qualified else None
    if chosen is None and qualified:
        chosen = qualified[0]
    print(f"qualified: {qualified}")
    print(f"chosen switch: {chosen}")
    if chosen is None:
        sys.exit("[FAIL] no candidate qualified")
    print()

    case("D", "D", {"DO_NOT_TRACK": "1", "RELATE_TELEMETRY": "on"})
    print()

    print(f"F a copy of A's HOME (spool present), then the query with {chosen}  <home:F>")
    shutil.copytree(homes["A"], root / "F")
    before = listing(root / "F")
    print(f"   before: {len(telemetry(before['names']))} telemetry files present")
    print(f"   query: {query(root / 'F', chosen)}")
    show("F", before, listing(root / "F"))


if __name__ == "__main__":
    main()
