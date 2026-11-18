"""One readiness probe of a Relate server, run as a short-lived child process.

``relate_server`` runs this module under ``subprocess.run(timeout=...)`` so a
probe that hangs at any point (connect, auth, query, MCP) is killed by the
parent's deadline instead of depending on the Neo4j driver's timeout
semantics. Prints one JSON object on success and exits 0; exits 1 otherwise.

The password arrives in ``PREFLIGHT_PROBE_PASSWORD``, never on argv.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request

_INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "preflight-readiness", "version": "0"},
    },
}


def _post(url: str, auth: str | None) -> tuple[int, str]:
    req = urllib.request.Request(
        url,
        data=json.dumps(_INIT).encode(),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        },
    )
    if auth is not None:
        req.add_header("Authorization", "Basic " + base64.b64encode(auth.encode()).decode())
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")


def _jsonrpc_body(text: str) -> dict:
    text = text.strip()
    if text.startswith("{"):
        return json.loads(text)
    for line in text.splitlines():  # text/event-stream framing
        if line.startswith("data:"):
            return json.loads(line[5:].strip())
    raise ValueError("no JSON-RPC body in MCP response")


def probe(bolt_uri: str | None, mcp_url: str | None, user: str, password: str) -> dict:
    result: dict = {}
    if bolt_uri:
        import neo4j

        with neo4j.GraphDatabase.driver(
            bolt_uri, auth=(user, password), connection_timeout=2, max_transaction_retry_time=0
        ) as driver:
            records, summary, _ = driver.execute_query("RETURN 1 AS x")
            result.update(return_1=records[0]["x"], agent=summary.server.agent)
    if mcp_url:
        status, body = _post(mcp_url, f"{user}:{password}")
        if status != 200:
            raise RuntimeError(f"MCP initialize returned HTTP {status}")
        result["mcp_server_info"] = _jsonrpc_body(body)["result"]["serverInfo"]
        result["mcp_unauthenticated_status"] = _post(mcp_url, None)[0]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bolt-uri")
    parser.add_argument("--mcp-url")
    parser.add_argument("--user", required=True)
    args = parser.parse_args()
    if not (args.bolt_uri or args.mcp_url):
        parser.error("give --bolt-uri, --mcp-url, or both")
    try:
        out = probe(args.bolt_uri, args.mcp_url, args.user, os.environ["PREFLIGHT_PROBE_PASSWORD"])
    except Exception as exc:  # any failure means "not ready yet"
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
