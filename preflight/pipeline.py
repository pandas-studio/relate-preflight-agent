"""Graph setup before the agent runs: toolgraph steps, then containment.

    reset (optional) -> init-schema -> crawl -> ingest-manifest -> write_containment

Each toolgraph step runs through ``scripts/tg``'s environment
(``preflight/toolgraph_env.py``); a non-zero exit stops the pipeline. The
fixture server is crawled in catalog mode: servers.yaml passes it no env.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

from preflight.containment import write_containment
from preflight.paths import REPO
from preflight.resources import ResourceTable
from preflight.toolgraph_env import toolgraph_argv, toolgraph_env

GOVERNANCE_FILE = REPO / "fixtures" / "governance.yaml"


class PipelineError(RuntimeError):
    pass


def fixture_server_command(python: str = sys.executable) -> list[str]:
    return [python, "-I", "-m", "fixtures.server"]


def write_servers_yaml(path: Path) -> Path:
    command = fixture_server_command()
    servers = {
        "servers": [
            {"name": "fixture", "transport": "stdio", "command": command[0], "args": command[1:]}
        ]
    }
    path.write_text(yaml.safe_dump(servers), encoding="utf-8")
    return path


def run_tg(args: list[str], env: dict, cwd: Path) -> str:
    done = subprocess.run(toolgraph_argv(*args), env=env, cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        tail = (done.stdout + done.stderr).strip().splitlines()[-5:]
        raise PipelineError(f"toolgraph {args[0]} exited {done.returncode}: {' | '.join(tail)}")
    return done.stdout


def prepare_graph(
    *,
    workdir: Path,
    bolt_port: int,
    password: str,
    driver,
    table: ResourceTable,
    governance: Path = GOVERNANCE_FILE,
    reset: bool = False,
) -> dict:
    """Run the pipeline against the writer on ``bolt_port``; returns write_containment's summary."""
    env = toolgraph_env(bolt_port=bolt_port, password=password)
    servers = write_servers_yaml(workdir / "servers.yaml")
    if reset:
        run_tg(["reset", "--yes"], env, workdir)
    run_tg(["init-schema"], env, workdir)
    run_tg(["crawl", "--servers", str(servers)], env, workdir)
    run_tg(["ingest-manifest", "--governance", str(governance)], env, workdir)
    with driver.session() as session:
        return write_containment(session, table)
