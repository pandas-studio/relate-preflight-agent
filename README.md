# relate-preflight-agent

Work in progress for the Relate by Neo4j Hackathon 2026.

An agent that checks every tool call against a policy graph stored in Relate before it runs: tool-level eligibility from an unmodified Toolgraph 0.4.1, argument-level resource checks, and multilingual (Korean/English) hybrid retrieval for tool discovery.

## Setup

Requirements: [uv](https://docs.astral.sh/uv/), Python 3.12–3.14, macOS (arm64/x86_64) or Linux (x86_64/arm64). Windows has a pinned binary in the install script but is not tested.

```sh
uv sync --frozen                                # the agent (LangGraph, MCP SDK 1.x)
uv sync --frozen --project envs/toolgraph       # toolgraph 0.4.1 (MCP SDK 2.x), its own env
scripts/install-relate.sh                       # Relate CLI v1.1.0, SHA256-verified
```

The two environments are separate because toolgraph 0.4.1 needs `mcp>=2.1.1,<3` and `langchain-mcp-adapters` 0.3.2 needs `mcp<2` ([measured](spikes/results/mcp-version-conflict.txt)). Toolgraph only ever runs as its own process.

Start the servers in one terminal (Ctrl-C stops them):

```sh
scripts/up.sh
```

This serves one store, `.relate/store`, through two Relate processes:

| process | surface | options | used by |
|---|---|---|---|
| writer | Bolt `bolt://127.0.0.1:17687` | `--no-safe --max-traversal-depth 32` | toolgraph, indexing, the execution gate |
| reader | MCP `http://127.0.0.1:17475/mcp` | `--read-only=live --safe --max-traversal-depth 32` | the agent |

The reader exposes only `read_cypher` and `get_schema`, refuses unbounded reads, and follows the writer's commits ([measured](spikes/results/split-servers.txt)). The writer runs without `--safe` because safe mode applies to every surface of a process and refuses toolgraph's own unbounded reads. The user is `neo4j`; the password is generated once into `.relate/auth` (mode 0600) and handed to both servers in the environment, never on a command line.

In another terminal:

```sh
scripts/tg init-schema
scripts/tg doctor          # expect: Overall status: HEALTHY
```

`scripts/tg` runs toolgraph with an environment built from an allowlist, so variables in your shell or a `.env` in the working directory cannot point it elsewhere.

An Anthropic API key is needed only for live agent runs. Put it in `.env` at the repository root (`ANTHROPIC_API_KEY=...`, then `chmod 600 .env`).

## Conformance

```sh
scripts/conformance.sh <scratch-dir>
```

Runs toolgraph v0.4.1's Neo4j-path test suite against a Relate writer over Bolt. Current result: 386 passed, 2 failed, and the two failures are exactly the ones listed in [conformance/expected-failures.txt](conformance/expected-failures.txt) ([measured](spikes/results/conformance.txt)).

## Known limits (measured, Relate CLI v1.1.0)

- Relate's Bolt surface does not enforce READ access mode; the agent never gets Bolt access.
- `--max-traversal-depth` refuses explicit bounds above N (`*1..33` with N=32) but admits unbounded `*`, also under `--safe`.
- `serve --help` lists no query time limit (only HTTP header and body deadlines); a 20-million-row `UNWIND` read ran to completion in about 3 s on both servers.
- `LOAD CSV FROM 'file:///etc/hosts'` was refused on both servers: the writer answered "LOAD CSV file unavailable", the reader's `read_cypher` "Only MATCH queries are allowed".

See [spikes/results/server-options.txt](spikes/results/server-options.txt).

### Resource containment and toolgraph 0.4.1

toolgraph 0.4.1 has no containment relation. This repo writes
`(:Resource)-[:CONTAINS]->(:Resource)` from [fixtures/resources.yaml](fixtures/resources.yaml)
right after `ingest-manifest` (`preflight/containment.py`), and the argument gate reads it.
Measured in [spikes/results/containment.txt](spikes/results/containment.txt):

- The edges survive `ingest-manifest` and `crawl`; `reset --yes` removes them, and
  the gate then reads the graph as not fresh. `doctor` stays HEALTHY.
- toolgraph's own queries do not follow `CONTAINS`. A DENY on `data-protected`
  does not make `check-access` refuse a tool that writes `root`; `blast-radius`
  reports `impacted: []` for that resource and policy, and `orphan-policies` lists
  both DENY policies. Only the argument gate applies inherited DENY.
- Resources that exist only for containment stay in the graph after the manifest
  stops naming them, and count in `crawl`'s resource total.
- The gate looks at most 16 hops up or down; the table loader refuses deeper trees.
