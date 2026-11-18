#!/usr/bin/env bash
# Serve this repo's Relate store (.relate/store) in the foreground:
#   writer  Bolt 127.0.0.1:17687, no --safe        (toolgraph, indexing, the gate)
#   reader  MCP  http://127.0.0.1:17475/mcp, --read-only=live --safe  (the agent)
# User neo4j; the password is generated once into .relate/auth (0600) and
# passed to both servers as RELATE_AUTH. Ctrl-C stops both.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$REPO/.venv/bin/python" -I -m preflight.up
