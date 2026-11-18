"""Entry point of scripts/tg: run toolgraph against this repo's Relate server."""

from __future__ import annotations

import os
import sys

from preflight.toolgraph_env import toolgraph_argv, toolgraph_env


def main() -> None:
    argv = toolgraph_argv(*sys.argv[1:])
    env = toolgraph_env()
    if os.name == "nt":
        import subprocess

        sys.exit(subprocess.call(argv, env=env))
    os.execve(argv[0], argv, env)


if __name__ == "__main__":
    main()
