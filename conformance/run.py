"""Run toolgraph v0.4.1's Neo4j-path tests against a Relate writer over Bolt.

Steps: clone the v0.4.1 tag and check its commit, apply the 6-line Bolt stub
(conformance/bolt-stub.patch: the session container fixture returns
RELATE_BOLT_URL instead of starting Docker), ``uv sync --frozen`` that checkout,
start a writer with the tests' fixed credential (neo4j:testpass) on a fresh
store, run ``pytest -m neo4j`` with a JUnit report, and compare the failures
with conformance/expected-failures.txt by test id.

Every run clones and verifies a fresh checkout; there is no reuse path. Without the
network, clone from a local repository holding the tag instead (``--source``, a
``file://`` URL, passed to git as given; ``file://`` is also what makes ``--depth 1``
apply to a local clone): CI first runs ``--fetch-only`` (clone, check, patch and
``uv sync``, which also fills the uv cache, then stop before any Relate process), then
the suite in a network namespace with ``--source file://<fetch-dir>/toolgraph``, which
clones afresh from that fetch (its committed objects only, so the fetch's working tree
is not carried over) and syncs from the cache (``UV_OFFLINE=1``).

Usage: .venv/bin/python conformance/run.py <work-dir> [--max-traversal-depth N]
       [--source file://...]   (omit the depth for the server default, 500)
       .venv/bin/python conformance/run.py <work-dir> --fetch-only
A suite run exits 0 only if pytest exits 1, the fresh report has EXPECTED_PASSED
passes, no errors and no skips, and its failures are exactly the expected test ids,
each with a message starting with the expected text. ``--fetch-only`` exits 0 once
the checkout is cloned, checked, patched and synced; it runs no tests. Without
``--source`` the run uses ``<work-dir>`` itself and replaces an earlier checkout
there, and a suite run (not ``--fetch-only``) also its report. With ``--source`` (a
``file://`` URL with no user information, query or fragment; the GitHub URL passed
explicitly is refused, leave the flag out for it) it makes a new directory inside
``<work-dir>`` (``run-*``, printed) for its checkout, store and report, so nothing
that was in ``<work-dir>`` is removed or overwritten; ``uv sync`` still uses the
shared uv cache. Either way the git commands run without the variables git itself
lists as repository-local (``git rev-parse --local-env-vars``: ``GIT_DIR``,
``GIT_WORK_TREE``, ``GIT_INDEX_FILE`` and the rest), so a caller's setting cannot
point them at another repository or working tree.
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import tempfile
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


def git_env() -> dict[str, str]:
    """This environment without the variables git lists as repository-local.

    A caller's ``GIT_DIR`` or ``GIT_WORK_TREE`` (set inside a git hook, say) would
    otherwise make ``git -C <checkout>`` read or patch another repository. The list
    comes from git itself, which prints it whatever those variables hold.
    """
    names = subprocess.run(
        ["git", "rev-parse", "--local-env-vars"], check=True, capture_output=True, text=True
    ).stdout.split()
    return {k: v for k, v in os.environ.items() if k not in names}


def checkout(work: Path, source: str = TOOLGRAPH_REPO) -> Path:
    src = work / "toolgraph"
    env = git_env()
    # Only the default source replaces an earlier checkout; any other source may live
    # in it, and main() gives such a run a new directory (git refuses a non-empty one).
    if source == TOOLGRAPH_REPO and src.exists():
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
            "--",
            source,
            str(src),
        ],
        env=env,
    )
    head = subprocess.run(
        ["git", "-C", str(src), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()
    if head != COMMIT:
        sys.exit(f"{TAG} is {head}, expected {COMMIT}")
    sh(["git", "-C", str(src), "apply", str(REPO / "conformance" / "bolt-stub.patch")], env=env)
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
    parser.add_argument(
        "--source",
        default=None,
        help="a file:// URL to clone the tag from instead of GitHub, such as "
        "file://<fetch-dir>/toolgraph, a --fetch-only run's checkout (no network); "
        "with it the run works in a new run-* directory inside <work>",
    )
    parser.add_argument(
        "--fetch-only",
        action="store_true",
        help="clone, check, patch and uv sync, then stop before any Relate process",
    )
    args = parser.parse_args()
    if args.fetch_only and args.max_traversal_depth is not None:
        parser.error("--fetch-only starts no writer; --max-traversal-depth has no effect")
    if args.source is not None:
        # Plain string tests, so that no parser can fail and repeat a credential in its
        # error: what is left is file://<authority without user information>/<path>,
        # with no query or fragment (the clone line prints the source). The message
        # does not repeat the value.
        authority = args.source.removeprefix("file://").split("/", 1)[0]
        if (
            not args.source.startswith("file://")
            or "@" in authority
            or "?" in args.source
            or "#" in args.source
        ):
            parser.error("--source takes a file:// URL with no user information, query or fragment")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if args.source is not None:
        # a new, uniquely named directory for the run's checkout, store and report
        work = Path(tempfile.mkdtemp(prefix="run-", dir=work))
        print(f"work directory: {work}", flush=True)
    src = checkout(work, args.source or TOOLGRAPH_REPO)
    if args.fetch_only:
        print(f"fetched: {src}")
        return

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
