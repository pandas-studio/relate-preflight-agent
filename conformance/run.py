"""Run toolgraph v0.4.1's Neo4j-path tests against a Relate writer over Bolt.

Steps: clone the v0.4.1 tag and check its commit, apply the 6-line Bolt stub
(conformance/bolt-stub.patch: the session container fixture returns
RELATE_BOLT_URL instead of starting Docker), ``uv sync --frozen`` that checkout,
start a writer with the tests' fixed credential (neo4j:testpass) on a fresh
store, run ``pytest -m neo4j`` with a JUnit report, and compare the failures
with conformance/expected-failures.txt by test id.

Every run clones and verifies a fresh checkout; there is no reuse path.

Usage: .venv/bin/python conformance/run.py <work-dir> [--max-traversal-depth N]
       (omit the flag for the server default, 500)
Exit 0 only if pytest exits 1, the fresh report has EXPECTED_PASSED passes,
no errors and no skips, and its failures are exactly the expected test ids,
each with a message starting with the expected text.
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from preflight.paths import REPO, os_env
from preflight.relate_server import relate_writer

TOOLGRAPH_REPO = "https://github.com/memtomem/toolgraph"
TAG = "v0.4.1"
COMMIT = "b43d816a18ff01c7271c43ecb16b3773bec12840"
TEST_PASSWORD = "testpass"  # fixed by v0.4.1 tests/conftest.py
EXPECTED_PASSED = 386


def sh(argv: list[str], **kw) -> subprocess.CompletedProcess:
    print("+", " ".join(argv), flush=True)
    return subprocess.run(argv, check=True, **kw)


def expected_failures() -> dict[str, str]:
    """Test id -> the text its JUnit failure message must start with."""
    out = {}
    for line in (REPO / "conformance" / "expected-failures.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            tid, message = (part.strip() for part in line.split(" | ", 1))
            out[tid] = message
    return out


def checkout(work: Path) -> Path:
    src = work / "toolgraph"
    if src.exists():
        shutil.rmtree(src)
    sh(
        [
            "git",
            "-c",
            "advice.detachedHead=false",
            "clone",
            "--quiet",
            "--depth",
            "1",
            "--branch",
            TAG,
            TOOLGRAPH_REPO,
            str(src),
        ]
    )
    head = subprocess.run(
        ["git", "-C", str(src), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    if head != COMMIT:
        sys.exit(f"{TAG} is {head}, expected {COMMIT}")
    sh(["git", "-C", str(src), "apply", str(REPO / "conformance" / "bolt-stub.patch")])
    sh(["uv", "sync", "--frozen", "--quiet", "--project", str(src)])
    return src


def test_id(case: ET.Element) -> str:
    """``tests/test_x.py::[Class::]name`` from a JUnit testcase's classname and name."""
    parts = case.get("classname", "").split(".")
    module = [p for p in parts if not p[:1].isupper()]
    classes = parts[len(module) :]
    return "::".join(["/".join(module) + ".py", *classes, case.get("name", "")])


def junit_results(path: Path) -> dict:
    out = {"passed": 0, "failed": {}, "errors": set(), "skipped": set()}
    for case in ET.parse(path).getroot().iter("testcase"):
        tid = test_id(case)
        if case.find("error") is not None:
            out["errors"].add(tid)
        elif (failure := case.find("failure")) is not None:
            out["failed"][tid] = failure.get("message") or ""
        elif case.find("skipped") is not None:
            out["skipped"].add(tid)
        else:
            out["passed"] += 1
    return out


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def verdict(returncode: int, res: dict, want: dict[str, str], label: str) -> tuple[bool, list[str]]:
    """Whether a run matches the expected baseline, with the report lines that say why."""
    lines = [
        f"writer --max-traversal-depth {label}: passed={res['passed']} "
        f"failed={len(res['failed'])} errors={len(res['errors'])} skipped={len(res['skipped'])}"
    ]
    mismatched = set()
    for tid, message in sorted(res["failed"].items()):
        if tid not in want:
            note = "  (UNEXPECTED)"
            mismatched.add(tid)
        elif not message.startswith(want[tid]):
            first = (message.splitlines() or [""])[0][:120]
            note = f"  (UNEXPECTED MESSAGE: {first!r})"
            mismatched.add(tid)
        else:
            note = ""
        lines.append(f"  failed: {tid}{note}")
    lines += [f"  error: {tid}  (UNEXPECTED)" for tid in sorted(res["errors"])]
    lines += [f"  skipped: {tid}  (UNEXPECTED)" for tid in sorted(res["skipped"])]
    missing = sorted(set(want) - set(res["failed"]))
    lines += [f"  expected failure did not fail: {tid}" for tid in missing]
    if res["passed"] != EXPECTED_PASSED:
        lines.append(f"  passed {res['passed']}, expected {EXPECTED_PASSED}")
    if returncode != 1:
        lines.append(f"  pytest exited {returncode}, expected 1")
    ok = (
        returncode == 1
        and res["passed"] == EXPECTED_PASSED
        and not missing
        and not mismatched
        and not res["errors"]
        and not res["skipped"]
    )
    return ok, lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("--max-traversal-depth", type=int, default=None)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    src = checkout(work)

    store = work / f"store-{os.getpid()}"
    port = free_port()
    report = work / "junit.xml"
    report.unlink(missing_ok=True)
    label = args.max_traversal_depth or "default (500)"
    with relate_writer(
        store,
        bolt_port=port,
        # Toolgraph's own public test credential, for a throwaway local server.
        password=TEST_PASSWORD,  # gitleaks:allow
        max_traversal_depth=args.max_traversal_depth,
    ):
        env = os_env()
        env["RELATE_BOLT_URL"] = f"bolt://127.0.0.1:{port}"
        python = src / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        done = subprocess.run(
            [
                str(python),
                "-m",
                "pytest",
                "-m",
                "neo4j",
                "-q",
                "-p",
                "no:cacheprovider",
                f"--junitxml={report}",
            ],
            cwd=src,
            env=env,
            capture_output=True,
            text=True,
        )
    tail = done.stdout.strip().splitlines()[-1:] or ["(no output)"]
    print(f"pytest exit={done.returncode}: {tail[0]}")
    if not report.is_file():
        sys.exit("pytest wrote no JUnit report")
    ok, lines = verdict(done.returncode, junit_results(report), expected_failures(), label)
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
