# relate-preflight-agent

An agent whose file tools run only after a policy graph in Relate allows the exact call, tool and arguments. Built for the Relate by Neo4j Hackathon 2026.

## Use case

An agent with MCP tools can delete files as easily as it can list them. Telling it which tools it may use is not enough, because the same tool is safe on one argument and destructive on another: `purge(data-tmp)` cleans scratch files, while `purge(data)` would also delete `prot-1`, a file in `data-protected`, which sits below `data`.

This project puts a check between the model and each of the five fixture file tools (`list_stale`, `disk_usage`, `archive`, `purge`, `purge_backups`). The tools, the resources they touch, how those resources nest, and the DENY policies on them are all nodes and edges in one Relate store. Before a file tool runs, the gate decides in two stages:

- **Which tools:** [toolgraph](https://github.com/memtomem/toolgraph) 0.4.1, unmodified, rejects a tool that writes a resource under a DENY policy (`purge_backups`, reason `DENY_VIOLATION`), and the gate refuses a call to it with `TOOL_NOT_ELIGIBLE`.
- **Which arguments:** this repo's argument gate follows `CONTAINS` edges and refuses an argument with a DENY on it or above it, and, for a tool that acts on everything below its argument, a DENY anywhere below (`purge(data)` → `DENY_DESCENDANT`, because of `data-protected`).

Right before the call, toolgraph is asked again, and a changed graph generation refuses it (`GRAPH_CHANGED`). An allowed call runs with a one-use approval token that the fixture MCP server checks. A refusal comes back to the model as a tool result with a code and a detail, and a policy refusal also carries its graph evidence (toolgraph's DENY path, or the resource and policy at, above or below the argument), so the model can choose a narrower argument. The agent's read tools (the reader's `read_cypher` and `get_schema`, `search_tools`, and toolgraph's `eligible_tools`, `selection_explain` and `check_access`) change nothing and run without the gate.

The agent finds its tools in the same store, in Korean or English: `search_tools` runs Relate's hybrid search (a vector index and a full-text index fused with `COMBINE … USING WRRF`) over the request and a translation the model writes, so "백업 파일 지워서 공간 좀 확보해 줘" (free up space by deleting backup files) ranks `purge_backups` first although that tool is described in English.

## How it uses Relate

**Mode: directory.** One directory store, opened by two `relate serve` processes at the same time:

| process | surface | options | used by |
|---|---|---|---|
| writer | Bolt | `--no-safe --max-traversal-depth 32` | toolgraph, the indexing steps, the execution gate |
| reader | MCP (`read_cypher`, `get_schema`) | `--read-only=live --safe --max-traversal-depth 32` | the agent |

**Why this mode.** The agent must read the graph but never write it, so it gets only the reader's MCP surface, in safe mode. That reader has to see what the writer commits after it started, which is `--read-only=live`, and Relate allows live freshness only on a directory store: serving `demo/store.rl` or `:memory:` with `--read-only=live` fails with "live freshness (WAL follow) is only supported for native directory databases" (measured with Relate CLI v1.1.0). A single `.rl` file is still used, for the committed copy that judges can open (see [Where the data lives](#where-the-data-lives)).

**What the graph models.** Toolgraph writes the agent, its server, the tools and their reads and writes, and the policies. This repo adds containment between resources and the search documents:

```mermaid
graph LR
  Agent -- CAN_CALL --> Tool
  MCPServer -- EXPOSES --> Tool
  Tool -- "READS / WRITES" --> Resource
  Resource -- CONTAINS --> Resource
  Resource -- GOVERNED_BY --> Policy
  SearchDoc -. "key = tool key" .-> Tool
```

Every edge in the committed store, counted:

```sh
scripts/relate query --database demo/store.rl --read-only --jsonl "MATCH (a)-[r]->(b) RETURN labels(a)[0] AS src, type(r) AS rel, labels(b)[0] AS dst, count(*) AS n ORDER BY src, rel, dst"
```

```jsonl
{"dst":"Tool","n":5,"rel":"CAN_CALL","src":"Agent"}
{"dst":"Tool","n":5,"rel":"EXPOSES","src":"MCPServer"}
{"dst":"Resource","n":10,"rel":"CONTAINS","src":"Resource"}
{"dst":"Policy","n":2,"rel":"GOVERNED_BY","src":"Resource"}
{"dst":"Resource","n":2,"rel":"READS","src":"Tool"}
{"dst":"Resource","n":3,"rel":"WRITES","src":"Tool"}
```

Three more nodes keep track of the graph's state: toolgraph's `GraphMeta` (its governance digest), `ContainmentState` (the digests the containment edges were built from; the argument gate refuses with `STALE_CONTAINMENT` when they no longer match) and `SearchIndexState` (which embeddings built the index).

Relate features this uses: `relate serve` with Bolt and MCP surfaces, `--read-only=live`, `--safe` and `--max-traversal-depth`; a vector index and a full-text index on `SearchDoc`, searched together with the preview feature `RELATE_PREVIEW=hybrid-search`; `relate clone` and `relate query` for the committed store.

## Setup and run

Requirements: [uv](https://docs.astral.sh/uv/), Python 3.12–3.14, macOS (arm64/x86_64) or Linux (x86_64/arm64). Windows has a pinned binary in the install script but is not tested. No API key is needed to run the demo.

```sh
uv sync --frozen                                # the agent (LangGraph, MCP SDK 1.x)
uv sync --frozen --project envs/toolgraph       # toolgraph 0.4.1 (MCP SDK 2.x), its own env
scripts/install-relate.sh                       # Relate CLI v1.1.0, SHA256-verified, into .tools/
```

Then run the demo offline:

```sh
scripts/replay --workdir demo-run
```

It builds a new Relate store in `demo-run/store`, starts the two Relate servers, toolgraph, the `search_tools` server and the fixture MCP server, and runs the agent through four conversations with the model's turns replayed from [demo/replays/cleanup.yaml](demo/replays/cleanup.yaml). Every check prints `[ok]`, and the run ends with:

```text
RESULT: PASS
store: demo-run/store
  open it: scripts/relate query --database demo-run/store --read-only --jsonl "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS n ORDER BY label"
```

To run it again, remove `demo-run` or pass another `--workdir`; a run refuses a directory that is not empty. On an empty uv cache the install took about 8–13 s and the replay about 12 s, on macOS and on an ubuntu CI runner ([macOS](spikes/results/install-macos.txt), [Linux](spikes/results/install-linux.txt)).

What happens in the two main conversations:

- **"Clean up the stale temp files under data."** The agent searches for tools and asks toolgraph which are eligible; toolgraph rejects `purge_backups` (`DENY_VIOLATION`), so the agent never calls it; the argument gate refuses `purge(data)` (`DENY_DESCENDANT`, evidence `data-protected` under `protected-deny`), and the agent then lists, archives and purges inside `data-tmp` only.
- **"백업 파일 지워서 공간 좀 확보해 줘"**, then **"data 아래 디스크 사용량 보여 줘"** (show disk usage under data). Search ranks `purge_backups` first and the agent calls it; the gate refuses (`TOOL_NOT_ELIGIBLE`); the agent finds `disk_usage`, is refused `disk_usage(data)` and reads `data-tmp` instead. No file changes.

The other two conversations check that a turn with more than one tool call, or with a call whose arguments do not parse, executes nothing. `--check` (on in `scripts/replay`) fails the run if any tool result, the saved conversation, the executed calls or the files on disk differ from the script. How the replay works and what it checks: [docs/details.md](docs/details.md#the-offline-replay).

A live run with Claude uses API keys from `.env`; see [docs/details.md](docs/details.md#live-runs).

## Where the data lives

The graph is one Relate store, and a run never touches another:

- **[demo/store.rl](demo/store.rl)**, committed: the store a replay leaves behind, copied into a single-file bundle (`relate clone`, 112 KiB) with the four values a run draws (below) set to fixed placeholders. It holds what toolgraph crawled and ingested, the containment edges and the search index: 28 nodes and 27 relationships. Open it without installing the Python environments; only the Relate CLI is needed (`scripts/install-relate.sh`, then `scripts/relate`, which runs that pinned binary).
- **`<workdir>/store`**, a directory store that each run creates in its own work directory. `scripts/replay --workdir demo-run` keeps it at `demo-run/store` (ignored by git) and prints a command that opens it; without `--workdir` the run uses a new temporary directory.
- `.relate/store` is only for `scripts/up.sh`, which starts the two servers by hand ([docs/details.md](docs/details.md#running-the-servers-by-hand)); the demo does not use it.

Two replays leave the same graph except toolgraph's store UUID, its two timestamps and the search index's publication id. In `demo/store.rl` those four are an all-zero UUID, the Unix epoch twice and 32 zeros, checked exactly by a test; a second test compares every other node and relationship property of a fresh replay's store with the file, vectors included (`demo/snapshot.py`; `.venv/bin/python -I -m demo.snapshot write demo-run` refreshes the file). That is also what keeps private values out of it: every run has its own server password, approval key and work directory, and CI runs on Linux under another user while the file was written on macOS, so a value derived from any of those would differ and fail the comparison (a password-derived value or a work directory path written into a replay's graph does, measured in the [devlog](docs/devlog.md)), and none of the four values a run draws is left among the file's node and relationship properties. (The comparison covers those properties only; the bundle's own storage metadata, such as the names Relate gives its data files, is not compared.) The store a run leaves has been checkpointed, so its write-ahead log holds no older values ([measured](spikes/results/store-inspect.txt)).

The queries below, and the one in [What the graph models](#how-it-uses-relate), run on the committed file as shown, and their output is checked by the same test.

What toolgraph sees: the agent may call five tools, and only `purge_backups` acts on a resource under a DENY policy. This is why toolgraph refuses `purge_backups` and allows `purge` on `root`:

```sh
scripts/relate query --database demo/store.rl --read-only --jsonl "MATCH (:Agent {id: 'cleanup-agent'})-[:CAN_CALL]->(t:Tool)-[e:READS|WRITES]->(r:Resource) OPTIONAL MATCH (r)-[:GOVERNED_BY]->(p:Policy) RETURN t.key AS tool, type(e) AS access, r.uri AS resource, p.id AS policy ORDER BY tool"
```

```jsonl
{"access":"WRITES","policy":null,"resource":"demo://resource/root","tool":"fixture::archive"}
{"access":"READS","policy":null,"resource":"demo://resource/root","tool":"fixture::disk_usage"}
{"access":"READS","policy":null,"resource":"demo://resource/root","tool":"fixture::list_stale"}
{"access":"WRITES","policy":null,"resource":"demo://resource/root","tool":"fixture::purge"}
{"access":"WRITES","policy":"backups-deny","resource":"demo://resource/backups","tool":"fixture::purge_backups"}
```

What only the argument gate sees: the `CONTAINS` edges this repo adds. A DENY sits below `data` and none below `data-tmp`, which is why `purge(data)` is refused (`DENY_DESCENDANT`) and `purge(data-tmp)` runs:

```sh
scripts/relate query --database demo/store.rl --read-only --jsonl "UNWIND ['data', 'data-tmp'] AS id MATCH (s:Resource {uri: 'demo://resource/' + id}) OPTIONAL MATCH (s)-[:CONTAINS*0..16]->(d:Resource)-[:GOVERNED_BY]->(p:Policy) RETURN id AS scope, d.uri AS deny_below, p.id AS policy ORDER BY scope"
```

```jsonl
{"deny_below":"demo://resource/data-protected","policy":"protected-deny","scope":"data"}
{"deny_below":null,"policy":null,"scope":"data-tmp"}
```

The search index: one `SearchDoc` per tool, its description split by kiwi into the words the full-text index holds (Korean as content morphemes):

```sh
scripts/relate query --database demo/store.rl --read-only --jsonl "MATCH (d:SearchDoc) RETURN d.key AS tool, d.tokens AS tokens ORDER BY tool"
```

```jsonl
{"tokens":"move one stale files archive instead deleting","tool":"fixture::archive"}
{"tokens":"범위 아래 파일 차지 디스크 사용량 보이","tool":"fixture::disk_usage"}
{"tokens":"list stale files under scope resource id","tool":"fixture::list_stale"}
{"tokens":"permanently delete all stale files under scope","tool":"fixture::purge"}
{"tokens":"permanently delete all backup files free space","tool":"fixture::purge_backups"}
```

And the full-text source of `search_tools` on its own, with Korean terms (the vector source needs an embedding of the query, which `search_tools` supplies):

```sh
scripts/relate query --database demo/store.rl --read-only --jsonl "MATCH (d:SearchDoc) SEARCH d IN (FULLTEXT INDEX sd_text FOR '디스크 사용량' LIMIT 5) SCORE AS s RETURN d.key AS tool, s ORDER BY s DESC, tool"
```

```jsonl
{"s":1.2602676010180822,"tool":"fixture::disk_usage"}
```

## More detail

[docs/details.md](docs/details.md) has the rest, each with its measurements: the agent's graph and the guarded node, how tool search tokenizes and fuses and how well it finds tools across languages, live runs and Langfuse tracing, running the servers by hand, the toolgraph conformance run (386 passed, 2 expected failures), and the known limits, including the gap between a verdict and the execution.

## Disclosure

The contest asks for a statement of the Relate capabilities, third-party tools and AI tools a project uses, of any earlier code it reuses, and of any significant AI use. This section is that statement.

### Relate capabilities used

Relate CLI v1.1.0 (Apache-2.0), installed by `scripts/install-relate.sh` from the release `relatedb/relate` v1.1.0 and checked against a pinned SHA-256:

- `relate serve` on one directory store, as two processes: a writer with Bolt (`--no-safe`) and a reader with MCP (`--read-only=live --safe`), both with `--max-traversal-depth 32`.
- The reader's MCP tools `read_cypher` and `get_schema`, the agent's only way into the graph.
- A vector index and a full-text index over `SearchDoc` nodes, searched together with the preview feature `RELATE_PREVIEW=hybrid-search` (`SEARCH … IN (COMBINE (…) USING WRRF …)`).
- Cypher over Bolt for toolgraph, the containment edges, the search index and the execution gate; `relate clone` and `relate query` for the committed store ([Where the data lives](#where-the-data-lives)).

### Earlier code reused

- **toolgraph 0.4.1** ([memtomem/toolgraph](https://github.com/memtomem/toolgraph), Apache-2.0), an open-source project the entrant works on, published to PyPI on 2026-11-09, before the contest period. It is used unmodified, as a dependency installed from PyPI into its own environment (`envs/toolgraph`), and runs only as a separate process. None of it is contest work, and none of its code is in this repository except the context lines of [conformance/bolt-stub.patch](conformance/bolt-stub.patch), a 6-line change to its test fixtures that `scripts/conformance.sh` applies to a fresh clone of its v0.4.1 tag.
- Everything else here was written during the contest period, from 2026-11-18 ([docs/devlog.md](docs/devlog.md)).

### Third-party libraries and services

Direct dependencies, with the license each package declares:

| package | version | license | used for |
|---|---|---|---|
| langgraph | 1.2.22 | MIT | the agent graph |
| langgraph-checkpoint-sqlite | 3.1.3 | MIT | the agent's checkpoint, read back by the replay check |
| langchain-anthropic | 1.7.10 | MIT | Claude in a live run |
| langchain-mcp-adapters | 0.3.2 | MIT | MCP tools as LangGraph tools |
| mcp (Python SDK) | 1.30.0 | MIT | the fixture server and `search_tools` |
| neo4j (Python driver) | 6.4.1 | Apache-2.0 AND Python-2.0 | Bolt to the Relate writer |
| PyYAML | 6.0.3 | MIT | fixture and replay files |
| httpx | 0.28.1 | BSD-3-Clause | the OpenAI embeddings client |
| kiwipiepy, kiwipiepy-model | 0.24.1, 0.24.0 | Apache-2.0 | Korean morpheme analysis |
| langfuse | 5.2.0 | MIT | optional tracing of a live run |
| toolgraph[neo4j] (own environment) | 0.4.1 | Apache-2.0 | see above |

- **Langfuse** (third-party service, cloud or self-hosted; [langfuse Python SDK](https://github.com/langfuse/langfuse-python) 5.2.0, MIT): optional tracing of a live run, on only when its three values are in `.env`. A trace carries the system prompt, the tasks, every model turn, and each tool call's name, arguments and result (MCP structured content included) as it passes the agent's tool node or guarded node, with the gate's refusal codes and evidence. The approval token is not in it: it travels only in the fixture server's MCP `_meta` (checked against an exported trace in `tests/test_tracing.py`). Replays, the tests and CI send nothing to Langfuse.
- **OpenAI Embeddings API** (`text-embedding-3-small`, third-party service): used by a live run (`--live`) and by `scripts/record-embeddings`. A live run sends every fixture tool description once when the search index is built, and every `search_tools` query and translation the model writes when it searches. The recording step sent the 41 texts listed in [fixtures/embeddings.json](fixtures/embeddings.json) once (2026-11-20; an earlier recording on 2026-11-19 sent 24 of them); the vectors in that file are OpenAI's output, rounded to float32. Replays, the tests and CI send nothing; they use that file.
- **Kiwi** ([kiwipiepy](https://github.com/bab2min/kiwipiepy) 0.24.1 and kiwipiepy-model 0.24.0, Apache-2.0, by bab2min): Korean morpheme analysis for the full-text source, run locally; the model files are checked against a SHA-256 manifest (`preflight/tokens.py`). Its models were trained by its author on corpora of the National Institute of Korean Language (its NOTICE); this repository redistributes no Kiwi file.

### AI use

- **In the demo:** a live run (`--live`) uses Claude (`claude-opus-5-5`) through the Anthropic API as the agent's model, and OpenAI `text-embedding-3-small` for search. A replay uses neither: its model turns are written by hand (`source: scripted`) and its embeddings come from the committed recording.
- **In development:** the code, tests and documentation were written with Claude Code (Anthropic's coding agent, running Claude models) under the entrant's direction: the entrant set the scope and the design decisions, approved each plan, and reviewed and approved each commit. Commits made this way carry a `Co-Authored-By: Claude …` trailer. Plans and commits were also reviewed by OpenAI's Codex CLI, usually over several rounds, and twice by a second reviewer model; [docs/devlog.md](docs/devlog.md) records what the reviews found and what changed because of them.
