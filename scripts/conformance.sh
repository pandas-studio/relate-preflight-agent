#!/usr/bin/env bash
# Toolgraph v0.4.1 Neo4j-path conformance against a Relate writer (conformance/run.py).
# Usage: scripts/conformance.sh <work-dir> [--max-traversal-depth N]
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$REPO/.venv/bin/python" -I "$REPO/conformance/run.py" "$@"
