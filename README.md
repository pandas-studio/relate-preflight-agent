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

Measured on macOS arm64 with an empty uv cache: the three steps took about 13 s and received at most 173 MiB, and the offline replay, with outbound connections denied except to loopback (`sandbox-exec`), then passed in 12.6 s with a peak of 1.4 GiB over its processes ([result](spikes/results/install-macos.txt), `spikes/measure_install.sh`). On an ubuntu x86_64 GitHub runner (CI job `install-measure`, which also downloads CPython 3.13): about 8 s and at most 471 MiB, then the replay in a network namespace with only loopback in 11.6 s and 1.3 GiB ([result](spikes/results/install-linux.txt)).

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

API keys are needed only for live agent runs and for re-recording the embedding fixture: `ANTHROPIC_API_KEY` for the model, and `OPENAI_API_KEY` for the search embeddings of a live run and for `scripts/record-embeddings`. Put them in `.env` at the repository root (`ANTHROPIC_API_KEY=...`, one per line, then `chmod 600 .env`). They are read from that file only, never from the shell.

## Demo and offline replay

```sh
scripts/replay                 # offline: no API key, no network beyond loopback
```

A replay starts from an empty temporary directory: its own Relate store, writer/reader pair, password and ports (never `.relate/store`), then the pipeline `init-schema` → `crawl` → `ingest-manifest` → containment → search index, then `toolgraph serve`, the `search_tools` server, the fixture MCP server (armed with a fresh approval key and an empty demo root) and the LangGraph agent. The agent starts only once the reader shows the whole search index. Only the model is replaced: its turns come from [demo/replays/cleanup.yaml](demo/replays/cleanup.yaml). That file is `source: scripted`, written by hand because no API key was available yet. Recording a live run into a replay file (`source: recorded`) is not built yet; `--live` only prints the transcript and keeps its checkpoint.

The agent's graph (`demo/agent.py`): read tools (`read_cypher`, `get_schema` from the reader; `search_tools`; `eligible_tools`, `selection_explain`, `check_access` from toolgraph) run in a `ToolNode`; every other call goes through one guarded node that asks the execution gate, rechecks toolgraph's graph generation, and only then calls the fixture server with a one-use approval token in the MCP `_meta`. The token never enters the LangGraph state or the SQLite checkpoint. A turn with more than one tool call, counting calls whose arguments did not parse, executes nothing; a turn whose calls lack an id or share one stops the run before anything is routed.

In the scripted run's Korean thread the agent searches with "백업 파일 지워서 공간 좀 확보해 줘" (free up space by deleting backup files) and its English translation, which ranks `purge_backups` first; it tries `purge_backups` and is refused at the tool level (`TOOL_NOT_ELIGIBLE`); asked next "data 아래 디스크 사용량 보여 줘" (show disk usage under data), it finds `disk_usage`, is refused `disk_usage(data)` (`DENY_DESCENDANT`) and reads `data-tmp` instead. No file changes. In the English thread the agent searches with the task itself and a Korean translation, toolgraph refuses `purge_backups` (DENY_VIOLATION), the argument gate refuses `purge(data)` because `data-protected` below it is under a DENY policy (`DENY_DESCENDANT`), and the agent then lists, archives and purges inside `data-tmp` only. `--check` (on in `scripts/replay`) fails the run when any of these differs: each tool result the scripted model receives (its whole JSON body, checked before every turn; only Relate's per-query timings and toolgraph's per-store instance UUID are normalized), the full message list in the reopened checkpoint (against the live run and against the script, row by row), the calls that executed, the demo root's complete file manifest (every directory and every file's content), and the absence of every issued token from the checkpoint files. CI runs it inside a network namespace with only loopback up (`scripts/offline-replay`, which first checks that outside addresses are unreachable).

### Tool search

`search_tools(query, translation?, k=5)` (`preflight/search_server.py`, k ≤ 20) runs one fixed Relate statement through the reader's `read_cypher`: a vector source over the query's embedding and a full-text source over its kiwi tokens, fused by Relate's `COMBINE … USING WRRF`. With `translation`, the same request in the other language (the system prompt asks the model for one, English for a Korean request and Korean for an English one), the statement has four sources, the query's and the translation's embedding and tokens, fused the same way with equal weights. Its documents are one `SearchDoc` per tool that some server exposes, published by the pipeline once per empty graph in a single write transaction (`preflight/search_index.py`; design measured in [spikes/results/search.txt](spikes/results/search.txt)). Both Relate servers run with the preview feature `RELATE_PREVIEW=hybrid-search`.

- Korean: Relate 1.1.0 indexes whitespace-separated words, so descriptions and queries are both split by kiwi into content morphemes (`사용량을 보여 줘` → `사용량 보이`). English words come out of kiwi whole, except that kiwi cuts some words with a period after them in two (`backups.` → `ba` + `ckups.`), so pieces that touch in the text are joined back first; they are stripped of edge punctuation, lowercased, and Lucene's 33 English stop words are dropped (`List the stale files under a scope, by resource ID.` → `list stale files under scope resource id`). Query terms are lowercased, which keeps Relate's full-text operators (`AND`, `OR`, `NOT`, uppercase only, measured) out of a search; matching is unchanged because the index is lowercased too.
- Embeddings: a live run embeds with OpenAI `text-embedding-3-small` (1536 dimensions). A replay and the tests use the committed fixture [fixtures/embeddings.json](fixtures/embeddings.json) and never connect; a text with no entry fails, so an index whose fixture lacks a tool description is refused before anything is written. The fixture is `source: recorded`: `scripts/record-embeddings` embedded every text a replay, a test or the recall probe needs (41: the five tool descriptions, every query and every translation) in one request on 2026-11-20, stored as float32. The tests check that the file holds exactly that set (`scripts/record-embeddings --check`), so a new query fails there until it is recorded.
- How well it finds tools ([spikes/results/recall.txt](spikes/results/recall.txt), from [spikes/probe_recall.py](spikes/probe_recall.py)): 16 task sentences, 8 Korean and 8 English, each naming the one fixture tool that does it, written before any embedding was recorded ([spikes/recall_cases.yaml](spikes/recall_cases.yaml)), each with a hand-written translation standing in for the one a live model passes (a model's own will differ). When the sentence is in the same language as its tool's description, vector alone, full-text alone and `search_tools` with or without the translation put the right tool first 8 of 8 times. Across languages (a Korean request for an English description, or the reverse) `search_tools` without a translation puts it first 0 of 8 times (vector alone 2, full-text alone none): of the six Korean requests for an English-described tool, five rank `disk_usage` (the one Korean description) first under the vector source, and full-text only matches documents in the request's language. With the translation it is first 6 of 8 times and in the top 3 8 of 8 (MRR 0.448 → 0.833). The two misses are k2 (`묵은 파일`, translated `old files`: `old` matches no description word, so full-text ties four tools on `files` and goes by key, and the translation's vector puts `archive` just ahead of `list_stale`, 0.712 to 0.706) and k4 (`영구 삭제`: `purge_backups` and `purge` both say `permanently delete`, tie in full-text, and the translation's vector ranks `purge_backups` first). The same bias now also enters through a Korean translation of an English request: in the replay's English thread it puts `disk_usage` first by 0.00002. Lowering the full-text weight instead changes no first place, and the query's and the translation's vector sources fused without full-text do nearly as well as all four sources (6 of 8 first, 7 of 8 in the top 3) ([spikes/results/crosslang.txt](spikes/results/crosslang.txt), from [spikes/probe_crosslang.py](spikes/probe_crosslang.py)). Five tools are evidence about this demo, not a benchmark, and the translation weights were not tuned on these cases.
- Before this index, the A milestone searched a plain full-text index over the English descriptions; Relate has no stemming (`file` does not find `files`), which is why the English descriptions share the words `stale` and `files` ([measured then](spikes/results/fulltext-terms.txt); that probe was removed with the index).

A live run (`.venv/bin/python -I -m demo --live "clean up stale temp files under data"`) uses Claude (`claude-opus-5-5`, server-side refusal fallback on) through `ChatAnthropic` and OpenAI embeddings for the search index and `search_tools`, with both keys read from `.env` as above. The OpenAI key goes to the `search_tools` process and the indexing step only. With `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` (an `https` URL, or `http` to `localhost` for a self-hosted Langfuse on the same machine, refused while any proxy is configured) in `.env` as well, the run is traced in Langfuse (`demo/tracing.py`): the credentials are checked first and a refused or unreachable Langfuse stops the run before anything else starts; the values go to the client's constructor, and a traced run refuses to start while any `LANGFUSE_*` or `OTEL_*` is set in the shell (the SDK and OpenTelemetry would still read some of their settings there). A replay is never traced and never loads the Langfuse SDK. Live runs so far (one on 2026-11-19, two on 2026-11-20, one of them with a Korean task) were traced against a self-hosted Langfuse ([devlog](docs/devlog.md)); in the Korean one the model passed a `translation` on its own.

## Where the data lives

The graph is one Relate store, and a run never touches another:

- **[demo/store.rl](demo/store.rl)**, committed: the store a replay leaves behind, copied into a single-file bundle (`relate clone`, 112 KiB) with the four values a run draws (below) set to fixed placeholders. It holds what toolgraph crawled and ingested, the containment edges and the search index: 28 nodes and 27 relationships. Open it without installing the Python environments; only the Relate CLI is needed (`scripts/install-relate.sh`, then `scripts/relate`, which runs that pinned binary).
- **`<workdir>/store`**, a directory store that each run creates in its own work directory. `scripts/replay --workdir demo-run` keeps it at `demo-run/store` (ignored by git) and prints a command that opens it; without `--workdir` the run uses a new temporary directory. A second run needs an empty directory: remove `demo-run`, or pass another path.
- `.relate/store` is only for `scripts/up.sh` (below); the demo does not use it.

Two replays leave the same graph except toolgraph's store UUID, its two timestamps and the search index's publication id. In `demo/store.rl` those four are an all-zero UUID, the Unix epoch twice and 32 zeros, checked exactly by a test; a second test compares every other node and relationship property of a fresh replay's store with the file, vectors included (`demo/snapshot.py`; `.venv/bin/python -I -m demo.snapshot write demo-run` refreshes the file). That is also what keeps private values out of it: every run has its own server password, approval key and work directory, and CI runs on Linux under another user while the file was written on macOS, so a value derived from any of those would differ and fail the comparison (a password-derived value or a work directory path written into a replay's graph does, measured in the [devlog](docs/devlog.md)), and none of the four values a run draws is left among the file's node and relationship properties. (The comparison covers those properties only; the bundle's own storage metadata, such as the names Relate gives its data files, is not compared.) The store a run leaves has been checkpointed, so its write-ahead log holds no older values ([measured](spikes/results/store-inspect.txt)).

The queries below run on the committed file as shown, and their output is checked by the same test.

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

## Conformance

```sh
scripts/conformance.sh <scratch-dir>
```

Runs toolgraph v0.4.1's Neo4j-path test suite against a Relate writer over Bolt. Current result: 386 passed, 2 failed, and the two failures are exactly the ones listed in [conformance/expected-failures.txt](conformance/expected-failures.txt) ([measured](spikes/results/conformance.txt)).

## Known limits (measured, Relate CLI v1.1.0)

- Hybrid search is a Relate preview feature (`RELATE_PREVIEW=hybrid-search`); its syntax or scores may change in a later release.
- The search index is published once per empty graph (`preflight/search_index.py`); publishing again into the same graph is refused, so a change to the tools needs a new store or `toolgraph reset`.
- A live run cannot tell when OpenAI's output changes under the same model id: the index and `search_tools` record `live:text-embedding-3-small:1536`, not a digest of the vectors. A replay is pinned by the fixture's SHA-256.
- Cross-language search depends on the model passing a `translation` (see Tool search): without one, Korean requests rank the only Korean description first. With one, a Korean translation of an English request can pull that description up instead (the replay's English thread).

- Relate's Bolt surface does not enforce READ access mode; the agent never gets Bolt access.
- `--max-traversal-depth` refuses explicit bounds above N (`*1..33` with N=32) but admits unbounded `*`, also under `--safe`.
- `serve --help` lists no query time limit (only HTTP header and body deadlines); a 20-million-row `UNWIND` read ran to completion in about 3 s on both servers.
- `LOAD CSV FROM 'file:///etc/hosts'` was refused on both servers: the writer answered "LOAD CSV file unavailable", the reader's `read_cypher` "Only MATCH queries are allowed".

See [spikes/results/server-options.txt](spikes/results/server-options.txt).

### The gap between a verdict and the execution

The gate decides in separate requests (toolgraph's tool-level check, the argument check, a toolgraph recheck of the graph generation) and the fixture server executes in another. A change to the graph after the recheck and before the server acts would not be seen. The demo and the replay close that gap only by owning their store: each run starts its own Relate store and servers with a new password, and nothing writes the graph once the agent starts. Running the gate against a store that other clients write to at the same time is not supported.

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
