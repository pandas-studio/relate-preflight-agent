"""Where conformance/run.py clones toolgraph from, and its online-only fetch step.

CI fetches once with the network (``--fetch-only``), then runs the suite without it,
cloning afresh from that local fetch (``--source``). These tests use a local git
repository standing in for toolgraph, which is also a uv project with no dependencies.
Most tests record ``git apply`` of the Bolt stub and ``uv sync`` instead of running
them; the ones that say so apply a small stub and run ``uv`` for real, without the
network. No Relate process starts.
"""

from __future__ import annotations

import base64
import importlib.util
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "conformance_run", Path(__file__).resolve().parent.parent / "conformance" / "run.py"
)
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)


def git(cwd: Path, *args: str) -> str:
    # in the runner's own git environment: none of the caller's git variables, not
    # the caller's HOME, no global or system configuration, no template (a developer's
    # hooks, signing settings or ignore file would otherwise reach these fixture
    # commands)
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
        env=run.git_env(),
    ).stdout.strip()


# A uv project with nothing to install: no dependencies, and no [build-system], so
# uv does not build the project itself. LOCK is what `uv lock` writes for it.
PROJECT = """\
[project]
name = "upstream"
version = "0"
requires-python = ">=3.9"
dependencies = []
"""
LOCK = """\
version = 1
revision = 3
requires-python = ">=3.9"

[[package]]
name = "upstream"
version = "0"
source = { virtual = "." }
"""


def make_upstream(tmp_path: Path) -> Path:
    """A repository with the pinned tag; the caller sets COMMIT to its tagged commit.

    The tagged commit has a parent, so a ``--depth 1`` clone of it is shallow.
    """
    repo = tmp_path / "upstream"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "t@example.invalid")
    git(repo, "config", "user.name", "t")
    (repo / "tests").mkdir()
    (repo / "tests" / "conftest.py").write_text("# earlier\n")
    (repo / "pyproject.toml").write_text(PROJECT)
    (repo / "uv.lock").write_text(LOCK)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "earlier")
    (repo / "tests" / "conftest.py").write_text("# pinned\n")
    git(repo, "commit", "-q", "-am", "pinned")
    git(repo, "tag", run.TAG)
    return repo


@pytest.fixture
def upstream(tmp_path, monkeypatch) -> Path:
    """``make_upstream``'s repository, with COMMIT set to its tagged commit."""
    repo = make_upstream(tmp_path)
    monkeypatch.setattr(run, "COMMIT", git(repo, "rev-parse", "HEAD"))
    return repo


@pytest.fixture
def recorded(monkeypatch) -> list[list[str]]:
    """Run git for real, except ``git apply``; record ``uv`` instead of running it."""
    calls: list[list[str]] = []
    real = run.sh

    def sh(argv, **kw):
        calls.append(argv)
        if argv[0] == "uv" or "apply" in argv:
            return subprocess.CompletedProcess(argv, 0)
        return real(argv, **kw)

    monkeypatch.setattr(run, "sh", sh)
    return calls


def fetch(upstream: Path, work: Path) -> Path:
    """What the online step leaves: a shallow clone of the tag, the stub patch in its tree."""
    src = work / "toolgraph"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", "--branch", run.TAG, upstream.as_uri(), str(src)],
        check=True,
        env=run.git_env(),
    )
    assert git(src, "rev-parse", "--is-shallow-repository") == "true"
    (src / "tests" / "conftest.py").write_text("# pinned\n# patched by the stub\n")
    (src / "stray.txt").write_text("left over\n")
    return src


def test_a_clone_from_a_local_fetch_is_fresh_and_pinned(tmp_path, upstream, recorded):
    fetched = fetch(upstream, tmp_path / "fetch")
    src = run.checkout(tmp_path / "work", source=fetched.as_uri())
    assert src == tmp_path / "work" / "toolgraph"
    assert git(src, "rev-parse", "HEAD") == run.COMMIT
    # cloned through file://, so --depth 1 applied (a plain local path ignores it)
    assert git(src, "rev-parse", "--is-shallow-repository") == "true"
    # committed content only: the fetch's working-tree edit and stray file stay behind
    assert (src / "tests" / "conftest.py").read_text() == "# pinned\n"
    assert not (src / "stray.txt").exists()
    # the fetch itself is not touched
    assert (fetched / "stray.txt").read_text() == "left over\n"
    assert "patched by the stub" in (fetched / "tests" / "conftest.py").read_text()
    # the stub patch and uv sync are applied to the new clone, not the fetch
    applies = [a for a in recorded if "apply" in a]
    syncs = [a for a in recorded if a[0] == "uv"]
    assert applies == [
        ["git", "-C", str(src), "apply", str(run.REPO / "conformance" / "bolt-stub.patch")]
    ]
    assert syncs == [["uv", "sync", "--frozen", "--quiet", "--project", str(src)]]
    clones = [a for a in recorded if "clone" in a]
    assert len(clones) == 1 and clones[0][-3:] == ["--", fetched.as_uri(), str(src)]


def test_a_file_url_reaches_git_as_given(tmp_path, monkeypatch):
    # "file://other-host/x" also spells the relative path "file:/other-host/x"; a
    # directory of that name under cwd does not change what git is given
    monkeypatch.chdir(tmp_path)
    (tmp_path / "file:" / "other-host" / "x").mkdir(parents=True)
    calls = []

    def sh(argv, **kw):
        calls.append(argv)
        raise SystemExit("stopped before running git")

    monkeypatch.setattr(run, "sh", sh)
    with pytest.raises(SystemExit, match="stopped before running git"):
        run.checkout(tmp_path / "work", source="file://other-host/x")
    assert calls[0][-3:] == ["--", "file://other-host/x", str(tmp_path / "work" / "toolgraph")]


def snapshot(root: Path) -> dict:
    """Everything under root, symlinks not followed: paths, link flags, file bytes."""
    return {
        str(p): (p.is_symlink(), p.read_bytes() if p.is_file() and not p.is_symlink() else None)
        for p in root.rglob("*")
    }


@pytest.mark.parametrize(
    "source",
    [
        "https://github.com/memtomem/toolgraph",  # the default, given explicitly
        "https://user:secret@mirror.invalid/toolgraph",
        "file://user:secret@host/toolgraph",
        "file://user:secret@host℀/toolgraph",  # urlparse raises, echoing the password
        "file:///tmp/toolgraph?access_token=secret",
        "file:///tmp/toolgraph#secret",
        "rel/dir",
        "/abs/dir",
    ],
)
def test_a_source_that_is_not_a_plain_file_url_is_refused(tmp_path, monkeypatch, capsys, source):
    # a used work directory: with the default source given explicitly, the old code
    # would have replaced its checkout and report
    work = tmp_path / "w"
    (work / "toolgraph").mkdir(parents=True)
    (work / "toolgraph" / "keep.txt").write_text("mine\n")
    (work / "junit.xml").write_text("<report/>\n")
    before = snapshot(tmp_path)
    monkeypatch.setattr("sys.argv", ["run.py", str(work), "--source", source, "--fetch-only"])
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert "--source takes a file:// URL with no user information, query or fragment" in (
        captured.err
    )
    assert "secret" not in captured.out + captured.err
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "where",
    [
        "is the source",
        "holds the source",
        "links to the source",
        "holds a report",
        "is a symlink to a used dir",
        "is reached through a missing dir and ..",
        "is a dangling symlink",
    ],
)
def test_with_a_source_the_run_gets_a_new_directory_and_nothing_existing_changes(
    tmp_path, upstream, recorded, monkeypatch, capsys, where
):
    source = fetch(upstream, tmp_path / "f")
    work = tmp_path / "w"
    if where == "is the source":
        work = source  # the fetch's checkout passed as the work directory too
        (source / "junit.xml").write_text("<report/>\n")
    elif where == "holds the source":
        source = fetch(upstream, work / "toolgraph" / "nested")
    elif where == "links to the source":
        work.mkdir()
        (work / "toolgraph").symlink_to(source)
    elif where == "holds a report":
        work.mkdir()
        (work / "junit.xml").write_text("<report/>\n")
    elif where == "is a symlink to a used dir":
        (tmp_path / "used").mkdir()
        (tmp_path / "used" / "junit.xml").write_text("<report/>\n")
        work.symlink_to(tmp_path / "used")
    elif where == "is reached through a missing dir and ..":
        (tmp_path / "used").mkdir()
        (tmp_path / "used" / "toolgraph").mkdir()
        (tmp_path / "used" / "toolgraph" / "keep.txt").write_text("mine\n")
        (tmp_path / "w-link").symlink_to(tmp_path / "used")
        work = tmp_path / "missing" / ".." / "w-link"
    else:
        work.symlink_to(tmp_path / "gone")
    before = snapshot(tmp_path)
    monkeypatch.setattr(
        "sys.argv", ["run.py", str(work), "--source", source.as_uri(), "--fetch-only"]
    )
    run.main()
    after = snapshot(tmp_path)
    # every entry that was there is still there, unchanged
    assert {p: after.get(p) for p in before} == before
    # the run made one new directory and cloned into it
    printed = [line for line in capsys.readouterr().out.splitlines() if "directory:" in line]
    run_dir = Path(printed[0].split("work directory: ", 1)[1])
    assert run_dir.name.startswith("run-") and run_dir.parent == work.resolve()
    assert str(run_dir) not in before
    assert git(run_dir / "toolgraph", "rev-parse", "HEAD") == run.COMMIT


def test_a_work_path_that_is_a_file_is_left_alone(tmp_path, upstream, recorded, monkeypatch):
    source = fetch(upstream, tmp_path / "f")
    work = tmp_path / "w"
    work.write_text("a file\n")
    monkeypatch.setattr(
        "sys.argv", ["run.py", str(work), "--source", source.as_uri(), "--fetch-only"]
    )
    with pytest.raises(OSError):
        run.main()
    assert work.read_text() == "a file\n"
    assert recorded == []


STUB = """\
diff --git a/tests/conftest.py b/tests/conftest.py
--- a/tests/conftest.py
+++ b/tests/conftest.py
@@ -1 +1,2 @@
 # pinned
+# stub
"""


def test_a_callers_git_repository_variables_reach_neither_repository(
    tmp_path, upstream, monkeypatch
):
    # a decoy repository with the same tests/conftest.py, which inherited GIT_DIR,
    # GIT_WORK_TREE and GIT_INDEX_FILE point at, as inside a git hook
    fetched = fetch(upstream, tmp_path / "fetch")
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    git(decoy, "init", "-q")
    git(decoy, "config", "user.email", "t@example.invalid")
    git(decoy, "config", "user.name", "t")
    (decoy / "tests").mkdir()
    (decoy / "tests" / "conftest.py").write_text("# pinned\n")
    git(decoy, "add", "-A")
    git(decoy, "commit", "-q", "-m", "decoy")
    # a real `git apply` of a small stub (only uv is recorded instead of run)
    (tmp_path / "repo" / "conformance").mkdir(parents=True)
    (tmp_path / "repo" / "conformance" / "bolt-stub.patch").write_text(STUB)
    monkeypatch.setattr(run, "REPO", tmp_path / "repo")
    real = run.sh
    monkeypatch.setattr(run, "sh", lambda argv, **kw: None if argv[0] == "uv" else real(argv, **kw))
    before = snapshot(decoy)
    monkeypatch.setenv("GIT_DIR", str(decoy / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(decoy))
    monkeypatch.setenv("GIT_INDEX_FILE", str(decoy / ".git" / "index"))
    src = run.checkout(tmp_path / "work", source=fetched.as_uri())
    assert snapshot(decoy) == before
    assert git(src, "rev-parse", "HEAD") == run.COMMIT
    assert (src / "tests" / "conftest.py").read_text() == "# pinned\n# stub\n"


def test_a_callers_uv_project_environment_is_not_the_one_synced(tmp_path, upstream, monkeypatch):
    # uv runs for real here (offline: the fixture project has nothing to install)
    fetched = fetch(upstream, tmp_path / "fetch")
    # a decoy environment uv would sync: it holds a distribution no project asks for
    decoy = tmp_path / "decoy"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(decoy)], check=True)
    (site,) = decoy.glob("lib/python*/site-packages")
    marker, info = site / "marker_pkg", site / "marker_pkg-1.0.dist-info"
    marker.mkdir()
    (marker / "__init__.py").write_text("x = 1\n")
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: marker-pkg\nVersion: 1.0\n")
    (info / "RECORD").write_text(
        "marker_pkg/__init__.py,,\nmarker_pkg-1.0.dist-info/METADATA,,\n"
        "marker_pkg-1.0.dist-info/RECORD,,\n"
    )
    (tmp_path / "repo" / "conformance").mkdir(parents=True)
    (tmp_path / "repo" / "conformance" / "bolt-stub.patch").write_text(STUB)
    monkeypatch.setattr(run, "REPO", tmp_path / "repo")
    # the same uv inputs for the run and for the control: an empty HOME, none of the
    # caller's uv settings, no network, and the interpreter this test runs on found
    # first on PATH (uv does not take a virtual environment's python from PATH)
    home = tmp_path / "home"
    home.mkdir()
    for name in [n for n in os.environ if n.startswith("UV_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"{Path(sys.base_prefix) / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(decoy))
    before = snapshot(decoy)
    src = run.checkout(tmp_path / "work", source=fetched.as_uri())
    assert snapshot(decoy) == before
    assert (src / ".venv" / "pyvenv.cfg").is_file()
    # control: the same sync of an equal checkout in the runner's own environment, with
    # only the caller's variable let through, goes to the decoy and removes the
    # distribution
    control = subprocess.run(
        ["uv", "sync", "--frozen", "--quiet", "--project", str(fetched)],
        env=run.uv_env(fetched) | {"UV_PROJECT_ENVIRONMENT": str(decoy)},
        capture_output=True,
        text=True,
    )
    assert control.returncode == 0, control.stderr
    assert not marker.exists()
    assert not (fetched / ".venv").exists()


HOOK = """\
#!/bin/sh
echo {name} >> "{log}"
exit 1
"""


@pytest.mark.parametrize("source", ["core.hooksPath", "init.templateDir"])
def test_a_global_git_hook_source_reaches_neither_the_fixtures_nor_the_clone(
    tmp_path, recorded, monkeypatch, source
):
    # a clean repository for the control to clone, made before HOME changes
    seed = tmp_path / "seed"
    seed.mkdir()
    git(seed, "init", "-q")
    git(seed, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q",
        "--allow-empty", "-m", "seed")  # fmt: skip
    # a HOME whose global git configuration names hooks that log and fail, either as
    # the hooks directory or as the template every new repository is made from
    log = tmp_path / "hooks.log"
    hooks = tmp_path / "hostile" / "hooks"
    hooks.mkdir(parents=True)
    for name in ("pre-commit", "post-checkout"):
        (hooks / name).write_text(HOOK.format(name=name, log=log))
        (hooks / name).chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    value = hooks if source == "core.hooksPath" else hooks.parent
    # written by git, which quotes the value: a path holding "#" or ";" would end there
    git(home, "config", "--file", str(home / ".gitconfig"), source, str(value))
    monkeypatch.setenv("HOME", str(home))

    def logged() -> list[str]:
        return log.read_text().splitlines() if log.exists() else []

    # control: with that HOME and nothing else, a commit and a clone both run a hook
    # and fail
    plain = {"PATH": os.environ["PATH"], "HOME": str(home), "GIT_CONFIG_NOSYSTEM": "1"}
    control = tmp_path / "control"
    subprocess.run(["git", "init", "-q", str(control)], check=True, env=plain)
    commit = subprocess.run(
        ["git", "-C", str(control), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
         "commit", "-q", "--allow-empty", "-m", "control"],
        env=plain,
        capture_output=True,
    )  # fmt: skip
    assert commit.returncode != 0
    assert logged() == ["pre-commit"]
    clone = subprocess.run(
        ["git", "clone", "-q", seed.as_uri(), str(tmp_path / "control-clone")],
        env=plain,
        capture_output=True,
    )
    assert clone.returncode != 0
    assert logged() == ["pre-commit", "post-checkout"]
    # the fixture commands and the runner's clone: no hook runs, none is installed
    upstream = make_upstream(tmp_path)
    monkeypatch.setattr(run, "COMMIT", git(upstream, "rev-parse", "HEAD"))
    fetched = fetch(upstream, tmp_path / "fetch")
    src = run.checkout(tmp_path / "work", source=fetched.as_uri())
    assert git(src, "rev-parse", "HEAD") == run.COMMIT
    assert logged() == ["pre-commit", "post-checkout"]
    assert not (upstream / ".git" / "hooks").exists()
    assert not (src / ".git" / "hooks").exists()


def through_home(home: Path) -> dict[str, str]:
    """The runner's git environment with only the caller's HOME let through: a control."""
    return run.git_env() | {"HOME": str(home)}


@pytest.mark.parametrize("name", ["ignore", "attributes"])
def test_a_git_file_under_the_callers_home_reaches_neither_the_fixtures_nor_the_clone(
    tmp_path, recorded, monkeypatch, name
):
    # the caller's HOME, before any fixture is made, holds git's default ignore file
    # hiding uv.lock, or its default attributes file checking text out with CRLF
    home = tmp_path / "home"
    (home / ".config" / "git").mkdir(parents=True)
    line = "uv.lock\n" if name == "ignore" else "* text eol=crlf\n"
    (home / ".config" / "git" / name).write_text(line)
    monkeypatch.setenv("HOME", str(home))
    upstream = make_upstream(tmp_path)
    monkeypatch.setattr(run, "COMMIT", git(upstream, "rev-parse", "HEAD"))
    fetched = fetch(upstream, tmp_path / "fetch")
    control = tmp_path / "control"

    def with_home(*args: str) -> str:
        return subprocess.run(
            ["git", *args], check=True, capture_output=True, text=True, env=through_home(home)
        ).stdout

    if name == "ignore":
        # control: with that HOME, the fixture's files added the fixture's way leave
        # uv.lock out of the index
        control.mkdir()
        with_home("-C", str(control), "init", "-q")
        (control / "pyproject.toml").write_text(PROJECT)
        (control / "uv.lock").write_text(LOCK)
        with_home("-C", str(control), "add", "-A")
        assert with_home("-C", str(control), "ls-files").split() == ["pyproject.toml"]
    else:
        # control: with that HOME, a clone of the same fetch has CRLF in its tree
        with_home("-C", str(tmp_path), "clone", "-q", fetched.as_uri(), str(control))
        assert (control / "tests" / "conftest.py").read_bytes() == b"# pinned\r\n"
    # the fixture commands and the runner's clone: every file tracked, bytes as committed
    assert "uv.lock" in git(upstream, "ls-files").split()
    src = run.checkout(tmp_path / "work", source=fetched.as_uri())
    assert "uv.lock" in git(src, "ls-files").split()
    assert (src / "tests" / "conftest.py").read_bytes() == b"# pinned\n"


@pytest.fixture
def challenge():
    """A loopback HTTP server asking for Basic credentials: its URL, and what it was sent.

    Each request's ``Authorization`` header (None without one) is appended to the list.
    """
    seen: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        timeout = 10  # for a read on the connection, so a stalled request ends

        def do_GET(self):
            sent = self.headers.get("Authorization")
            seen.append(sent)
            if sent is None:
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="test"')
            else:
                self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_port}/r.git", seen
    finally:
        srv.shutdown()
        srv.server_close()


def test_a_netrc_under_the_callers_home_is_not_sent(tmp_path, monkeypatch, challenge):
    url, seen = challenge
    home = tmp_path / "home"
    home.mkdir()
    (home / ".netrc").write_text("machine 127.0.0.1 login u password p\n")
    (home / ".netrc").chmod(0o600)
    monkeypatch.setenv("HOME", str(home))
    # both commands start in an empty repository of this test's own: ls-remote reads
    # the local configuration of the repository it is started in (a rewritten URL or
    # an extra header there would change what the server is sent)
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")

    def asked(env: dict[str, str]) -> list[str | None]:
        """What one ls-remote sent; git exits non-zero either way (401, then 404)."""
        seen.clear()
        subprocess.run(
            ["git", "-C", str(repo), "ls-remote", url],
            env=env | {"GIT_TERMINAL_PROMPT": "0"},
            capture_output=True,
            timeout=60,
        )
        return list(seen)

    # control: with that HOME, git answers the challenge with the file's credential
    assert "Basic " + base64.b64encode(b"u:p").decode() in asked(through_home(home))
    # the runner's environment: the request arrives, and no request carries one
    sent = asked(run.git_env())
    assert sent and set(sent) == {None}


def test_git_and_uv_get_the_allowlisted_environment_and_nothing_else_of_the_callers(
    tmp_path, monkeypatch
):
    caller = {
        "GIT_DIR": "/elsewhere/.git",
        "GIT_SSH_COMMAND": "ssh -i /elsewhere/key",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_GLOBAL": "/elsewhere/gitconfig",
        "GIT_TEMPLATE_DIR": "/elsewhere/template",
        "GIT_ATTR_NOSYSTEM": "0",
        "XDG_CONFIG_HOME": "/elsewhere/config",
        "VIRTUAL_ENV": "/elsewhere/venv",
        "UV_INDEX_URL": "https://mirror.invalid/simple",
        "UV_CONFIG_FILE": "/elsewhere/uv.toml",
        "UV_PROJECT_ENVIRONMENT": "/elsewhere/venv",
        "HTTPS_PROXY": "http://proxy.invalid:3128",
        "UV_OFFLINE": "1",
        "UV_CACHE_DIR": "/caller/uv-cache",
        "UV_PYTHON_INSTALL_DIR": "/caller/uv-python",
    }
    for name, value in caller.items():
        monkeypatch.setenv(name, value)
    base = run.os_env()
    assert not set(base) & set(caller)
    assert run.git_env() == base | {
        "HOME": os.devnull,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_ATTR_NOSYSTEM": "1",
        "GIT_TEMPLATE_DIR": "",
    }
    # a relative checkout path: the project environment is still an absolute path
    monkeypatch.chdir(tmp_path)
    assert run.uv_env(Path("work") / "toolgraph") == base | {
        "UV_OFFLINE": "1",
        "UV_CACHE_DIR": "/caller/uv-cache",
        "UV_PYTHON_INSTALL_DIR": "/caller/uv-python",
        "UV_CONFIG_FILE": os.devnull,
        "UV_PROJECT_ENVIRONMENT": str(Path.cwd() / "work" / "toolgraph" / ".venv"),
    }
    # HOME, set or not: git gets the null device in its place, uv the caller's own
    monkeypatch.setenv("HOME", "/caller/home")
    assert run.git_env()["HOME"] == os.devnull
    assert run.uv_env(Path("work") / "toolgraph")["HOME"] == "/caller/home"
    monkeypatch.delenv("HOME")
    assert run.git_env()["HOME"] == os.devnull
    assert "HOME" not in run.uv_env(Path("work") / "toolgraph")


def test_a_source_whose_tag_is_another_commit_is_refused(tmp_path, upstream, recorded, monkeypatch):
    monkeypatch.setattr(run, "COMMIT", "0" * 40)
    with pytest.raises(SystemExit, match="expected 0000000000"):
        run.checkout(tmp_path / "work", source=upstream.as_uri())
    assert not [a for a in recorded if a[0] == "uv"]


def test_the_default_source_is_the_pinned_repository(monkeypatch, tmp_path):
    seen = {}

    def checkout(work, source=run.TOOLGRAPH_REPO):
        seen["source"] = source
        raise SystemExit("stop")

    monkeypatch.setattr(run, "checkout", checkout)
    monkeypatch.setattr("sys.argv", ["run.py", str(tmp_path)])
    with pytest.raises(SystemExit, match="stop"):
        run.main()
    assert seen["source"] == "https://github.com/memtomem/toolgraph"


def test_fetch_only_stops_before_any_relate_process(monkeypatch, tmp_path, capsys):
    calls = []

    def checkout(work, source):
        calls.append((work, source))
        return work / "toolgraph"

    monkeypatch.setattr(run, "checkout", checkout)

    def no_writer(*a, **kw):
        raise AssertionError("--fetch-only started a Relate writer")

    monkeypatch.setattr(run, "relate_writer", no_writer)
    monkeypatch.setattr("sys.argv", ["run.py", str(tmp_path), "--fetch-only"])
    run.main()
    # the fetch itself ran (checkout's own behaviour is tested above), then nothing else
    assert calls == [(tmp_path.resolve(), run.TOOLGRAPH_REPO)]
    assert f"fetched: {tmp_path.resolve() / 'toolgraph'}" in capsys.readouterr().out


def test_fetch_only_refuses_a_writer_option(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        "sys.argv", ["run.py", str(tmp_path), "--fetch-only", "--max-traversal-depth", "32"]
    )
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 2
    assert "--fetch-only starts no writer" in capsys.readouterr().err
