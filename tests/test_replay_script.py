"""scripts/replay itself: its arguments and the missing-environment message, with no demo run.

The script is copied into an empty tree, so ``REPO`` is that tree, and the interpreter
it would start is a stand-in that only records its arguments.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="scripts/replay is Bash")

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "replay"
USAGE = "usage: scripts/replay [--workdir DIR] [--verbose] [replay-file]\n"
RUN = ["-I", "-m", "demo", "--replay"]


@pytest.fixture
def tree(tmp_path) -> Path:
    (tmp_path / "scripts").mkdir()
    shutil.copy(SCRIPT, tmp_path / "scripts" / "replay")
    return tmp_path


def _interpreter(tree: Path, mode: int = 0o755) -> Path:
    """A ``.venv/bin/python`` that writes its arguments, one per line, to ``<tree>/called``,
    and the directory it was started in to ``<tree>/cwd``."""
    python = tree / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\nprintf \'%s\\n\' "$@" > "{tree}/called"\npwd > "{tree}/cwd"\n')
    python.chmod(mode)
    return python


def _run(tree: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(tree / "scripts" / "replay"), *args], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize("how", ["absent", "not executable", "a directory"])
def test_without_the_environment_it_says_which_command_makes_it(tree, how):
    if how == "not executable":
        _interpreter(tree, 0o644)
    elif how == "a directory":
        (tree / ".venv" / "bin" / "python").mkdir(parents=True)
    done = _run(tree, "--workdir", str(tree / "work"))
    assert (done.returncode, done.stdout) == (2, "")
    assert done.stderr == "no .venv here: run uv sync --frozen (README: Setup and run)\n"
    assert not (tree / "called").exists() and not (tree / "work").exists()


@pytest.mark.parametrize(
    "args, passed",
    [
        ([], ["{default}", "--check", "--rca"]),
        (["--workdir", "w"], ["{default}", "--check", "--rca", "--workdir", "w"]),
        (["--verbose"], ["{default}", "--check", "--rca", "--verbose"]),
        (
            ["--workdir", "w", "--verbose"],
            ["{default}", "--check", "--rca", "--workdir", "w", "--verbose"],
        ),
        (
            ["--verbose", "--workdir", "w"],
            ["{default}", "--check", "--rca", "--workdir", "w", "--verbose"],
        ),
        (["--workdir", "w", "f.yaml"], ["f.yaml", "--check", "--rca", "--workdir", "w"]),
        (
            ["f.yaml", "--verbose", "--workdir", "./-w"],
            ["f.yaml", "--check", "--rca", "--workdir", "./-w", "--verbose"],
        ),
    ],
)
def test_it_passes_its_arguments_on_in_any_order(tree, args, passed):
    _interpreter(tree)
    done = _run(tree, *args)
    assert (done.returncode, done.stderr) == (0, "")
    called = (tree / "called").read_text().splitlines()
    assert called[: len(RUN)] == RUN
    file, rest = called[len(RUN)], called[len(RUN) + 1 :]
    if passed[0] == "{default}":
        assert Path(file).resolve() == (tree / "demo" / "replays" / "cleanup.yaml").resolve()
    else:
        assert file == passed[0]
    assert rest == passed[1:]
    # a relative directory or file is read from the repository root, where the run starts
    assert Path((tree / "cwd").read_text().strip()).resolve() == tree.resolve()


@pytest.mark.parametrize(
    "args",
    [
        ["--workdir"],
        ["--verbose", "--workdir"],
        ["--workdir", "--verbose"],
        ["--workdir", ""],
        ["--workdir", "-w"],
        ["--check"],
        ["-v"],
        ["a.yaml", "b.yaml"],
        ["--workdir", "w", "a.yaml", "b.yaml"],
        [""],
    ],
)
def test_arguments_it_cannot_read_start_nothing(tree, args):
    _interpreter(tree)
    done = _run(tree, *args)
    assert (done.returncode, done.stdout, done.stderr) == (2, "", USAGE)
    assert not (tree / "called").exists()
