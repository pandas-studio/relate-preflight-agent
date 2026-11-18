"""Graph setup before the agent runs: toolgraph steps, containment, then the full-text index.

    reset (optional) -> init-schema -> crawl -> ingest-manifest -> write_containment
        -> ensure_fulltext_index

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


# Relate 1.1.0 accepts IF NOT EXISTS here (a second plain CREATE fails with
# IndexAlreadyExists). IF NOT EXISTS also accepts an index of the same name with
# another definition, so the definition is read back and compared.
FULLTEXT_INDEX = "tool_text"
_CREATE_FULLTEXT = (
    f"CREATE FULLTEXT INDEX {FULLTEXT_INDEX} IF NOT EXISTS FOR (t:Tool) ON EACH [t.description]"
)
_SHOW_FULLTEXT = (
    "SHOW INDEXES YIELD name, type, labelsOrTypes, properties "
    "WHERE name = $name RETURN type, labelsOrTypes, properties"
)
_FULLTEXT_DEFINITION = {
    "type": "FULLTEXT",
    "labelsOrTypes": ["Tool"],
    "properties": ["description"],
}


class PipelineError(RuntimeError):
    pass


def ensure_fulltext_index(session) -> dict:
    """Create the Tool description full-text index if absent, and check its definition."""
    session.run(_CREATE_FULLTEXT).consume()
    rows = [dict(r) for r in session.run(_SHOW_FULLTEXT, name=FULLTEXT_INDEX)]
    if rows != [_FULLTEXT_DEFINITION]:
        raise PipelineError(f"index {FULLTEXT_INDEX} is not the expected definition: {rows}")
    return rows[0]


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
    """Run the pipeline against the writer on ``bolt_port``.

    Returns write_containment's summary. The full-text index is the last step,
    so a failure anywhere stops the run before an agent could search.
    """
    env = toolgraph_env(bolt_port=bolt_port, password=password)
    servers = write_servers_yaml(workdir / "servers.yaml")
    if reset:
        run_tg(["reset", "--yes"], env, workdir)
    run_tg(["init-schema"], env, workdir)
    run_tg(["crawl", "--servers", str(servers)], env, workdir)
    run_tg(["ingest-manifest", "--governance", str(governance)], env, workdir)
    with driver.session() as session:
        summary = write_containment(session, table)
        ensure_fulltext_index(session)
    return summary
