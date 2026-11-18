"""Entry point of scripts/tg: run toolgraph against this repo's Relate server."""

from __future__ import annotations

import os
import sys

from preflight.paths import AUTH_FILE, REPO
from preflight.toolgraph_env import toolgraph_argv, toolgraph_env

NO_AUTH = (
    f"{AUTH_FILE.relative_to(REPO)} does not exist yet: start the servers once with "
    "scripts/up.sh (it generates the password), then run scripts/tg again"
)
NO_TOOLGRAPH = "toolgraph env is missing: run `uv sync --frozen --project envs/toolgraph`"


def main() -> None:
    try:
        argv = toolgraph_argv(*sys.argv[1:])
    except FileNotFoundError:
        sys.exit(NO_TOOLGRAPH)
    if not AUTH_FILE.is_file():
        sys.exit(NO_AUTH)
    env = toolgraph_env()
    if os.name == "nt":
        import subprocess

        sys.exit(subprocess.call(argv, env=env))
    os.execve(argv[0], argv, env)


if __name__ == "__main__":
    main()
