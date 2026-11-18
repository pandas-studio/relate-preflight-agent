"""Entry point of scripts/up.sh: serve .relate/store in the foreground.

Starts the writer (Bolt, for toolgraph) and the reader (MCP, read-only, for the
agent) on the same store and waits. SIGINT (Ctrl-C) or SIGTERM stops both; if
either server exits on its own, the other is stopped and the exit status is 1.

SIGINT and SIGTERM handlers only record that a stop was asked for; they never
raise. Startup checks the record every 0.1 s (``cancelled``) and unwinds. So
no signal can interrupt starting or stopping the children, and a
second Ctrl-C while they stop changes nothing. (``signal.sigtimedwait`` would
take signals synchronously, but Python on macOS does not provide it.) The
children run in their own session, so a terminal Ctrl-C reaches only this
process, which then stops them.
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

from preflight import auth
from preflight.paths import (
    AUTH_FILE,
    DEFAULT_BOLT_PORT,
    DEFAULT_MCP_PORT,
    DEFAULT_STORE,
    RELATE_BIN,
    bolt_uri,
    mcp_url,
)
from preflight.relate_server import ServerStartError, StartCancelled, relate_pair

_stop_requested: list[int] = []


def _record_stop(signum, frame) -> None:
    _stop_requested.append(signum)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--auth-file", type=Path, default=AUTH_FILE)
    parser.add_argument("--bolt-port", type=int, default=DEFAULT_BOLT_PORT)
    parser.add_argument("--mcp-port", type=int, default=DEFAULT_MCP_PORT)
    args = parser.parse_args(argv)
    if not RELATE_BIN.is_file():
        print(f"{RELATE_BIN} is missing; run scripts/install-relate.sh", file=sys.stderr)
        return 1
    signal.signal(signal.SIGINT, _record_stop)
    signal.signal(signal.SIGTERM, _record_stop)
    password = auth.ensure_password(args.auth_file)
    try:
        with relate_pair(
            args.store,
            bolt_port=args.bolt_port,
            mcp_port=args.mcp_port,
            password=password,
            cancelled=lambda: bool(_stop_requested),
        ) as pair:
            print(f"writer: Bolt {bolt_uri(args.bolt_port)} (toolgraph, no --safe)", flush=True)
            print(f"reader: MCP {mcp_url(args.mcp_port)} (read-only, --safe)", flush=True)
            print(
                "user neo4j, password in .relate/auth; logs in .relate/; Ctrl-C stops both",
                flush=True,
            )
            while True:
                for proc in (pair.writer, pair.reader):
                    code = proc.process.poll()
                    if code is not None:
                        print(
                            f"{proc.role} exited with code {code}; see {proc.log_path}",
                            file=sys.stderr,
                        )
                        return 1
                if _stop_requested:
                    print("stopping", flush=True)
                    return 0
                time.sleep(0.2)
    except StartCancelled:
        print("stopped during startup", flush=True)
        return 0
    except ServerStartError as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
