# Details

The [README](../README.md) covers what this project does, how it uses Relate, how to run it and where the data lives. This page has the rest, with the measurements behind each part. Paths are relative to the repository root.

## The agent and the guarded node

The agent's graph (`demo/agent.py`): read tools (`read_cypher`, `get_schema` from the reader; `search_tools`; `eligible_tools`, `selection_explain`, `check_access` from toolgraph) run in a `ToolNode`; every other call goes through one guarded node that asks the execution gate, rechecks toolgraph's graph generation, and only then calls the fixture server with a one-use approval token in the MCP `_meta`. The token never enters the LangGraph state or the SQLite checkpoint. A turn with more than one tool call, counting calls whose arguments did not parse, executes nothing; a turn whose calls lack an id or share one stops the run before anything is routed. A guarded turn that does not succeed (a refusal, a multi-call turn, a server error) also writes its code and tool name, never a token, to the state's `error` channel, and the next agent turn clears it, so a trace reader that marks a step as failed where that channel first becomes truthy (tracegraph's LangGraph adapter does) sees each failed turn as its own error step; `--check` verifies, from the checkpoint history, that the channel is set once per such turn, as the script implies, by the checkpoint that added that turn's gate-log rows, and cleared right after.

## The offline replay

A replay starts from an empty directory (`--workdir`, or a new temporary one): its own Relate store, writer/reader pair, password and ports (never `.relate/store`), then the pipeline `init-schema` → `crawl` → `ingest-manifest` → containment → search index, then `toolgraph serve`, the `search_tools` server, the fixture MCP server (armed with a fresh approval key and an empty demo root) and the LangGraph agent. The agent starts only once the reader shows the whole search index. Only the model is replaced: its turns come from [demo/replays/cleanup.yaml](../demo/replays/cleanup.yaml). That file is `source: scripted`, written by hand because no API key was available yet. Recording a live run into a replay file (`source: recorded`) is not built yet; `--live` only prints the transcript and keeps its checkpoint.

In the scripted run's Korean thread the agent searches with "백업 파일 지워서 공간 좀 확보해 줘" (free up space by deleting backup files) and its English translation, which ranks `purge_backups` first; it tries `purge_backups` and is refused at the tool level (`TOOL_NOT_ELIGIBLE`); asked next "data 아래 디스크 사용량 보여 줘" (show disk usage under data), it finds `disk_usage`, is refused `disk_usage(data)` (`DENY_DESCENDANT`) and reads `data-tmp` instead. No file changes. In the English thread the agent searches with the task itself and a Korean translation, toolgraph refuses `purge_backups` (DENY_VIOLATION), the argument gate refuses `purge(data)` because `data-protected` below it is under a DENY policy (`DENY_DESCENDANT`), the agent reads the graph through the reader's `read_cypher` (the resources directly under `data`, at most ten, each with the DENY policies on or above it and below it), and then lists, archives and purges inside `data-tmp` only. The step after that read is scripted like every other; the read is in the run because the reader's real answer, rows, plan and all, has to equal the script's before the scripted `list_stale(data-tmp)` turn is given, and the gate still decides whether that call and the later ones run. The scripted model compares every tool result it receives with the script before each of its turns, with or without `--check` (the whole JSON body; only Relate's per-query timings and plan-cache state and toolgraph's per-store instance UUID are normalized), and a difference stops the run. `--check` (on in `scripts/replay`) also fails the run when any of these differs: the full message list in the reopened checkpoint (against the live run and against the script, row by row), the calls that executed, the demo root's complete file manifest (every directory and every file's content), and the absence of every issued token from the checkpoint files. With `--rca` (also on in `scripts/replay`) the run then builds its [root-cause-analysis store](#root-cause-analysis), and `--check` compares every row of its three queries with the file's `rca` section; a build that fails fails the run. CI runs it inside a network namespace with only loopback up (`scripts/offline-replay`, which first checks that outside addresses are unreachable).

Install and replay, measured on an empty uv cache: on macOS arm64 the three install steps took about 10 s and received at most 173.3 MiB, and the offline replay, root-cause-analysis stage included, with outbound connections denied except to loopback (`sandbox-exec`), then passed in 14.7 s with a peak of 1.4 GiB over its processes ([result](../spikes/results/install-macos.txt), `spikes/measure_install.sh`). On an ubuntu x86_64 GitHub runner (CI job `install-measure`, which also downloads CPython 3.13): about 10 s and at most 472.1 MiB, then the replay, root-cause-analysis stage included, in a network namespace with only loopback in 15.3 s and 1.3 GiB ([result](../spikes/results/install-linux.txt)).

The two Python environments are separate because toolgraph 0.4.1 needs `mcp>=2.1.1,<3` and `langchain-mcp-adapters` 0.3.2 needs `mcp<2` ([measured](../spikes/results/mcp-version-conflict.txt)). Toolgraph only ever runs as its own process.

## Root-cause analysis

`preflight/rca.py` builds `<workdir>/rca` from a finished run: `scripts/replay` does it once the servers and the checkpointer have closed (`--rca`), and `scripts/rca <workdir>` does it for a run directory that has none, then prints the three answers. The README shows the graph it adds and the queries. No server runs: the build is `relate clone` of the run's store, one `relate query --fetch-params` per conversation for the load, and `relate query --read-only --max-traversal-depth 32` for every read. Every variable-length pattern is `*1..32`, the bound the demo's servers allow, and a conversation with more than 32 steps is refused rather than half answered.

Where each part comes from:

- **Steps and causal edges:** `tracegraph ingest` on a private copy of the checkpoints, made through a read-only connection (LangGraph's saver opens a database read-write, which switches one in DELETE journal mode to WAL just by reading it, so only the copy is opened that way). tracegraph's step ids are the checkpoint ids, and only its raw `CAUSED_BY` edges are stored, not its derived tree.
- **What a step did:** read from the same checkpoints. A conversation must be one chain; each checkpoint's messages and gate log must extend its parent's; and what a checkpoint adds must answer the calls of the turn before it one to one, by the agent's own routing rule (one gate-log row per call the gate answers, none for a read tool). A request becomes a `Task`, a `search_tools` result `SUGGESTED` edges, an `eligible_tools` result `JUDGED` edges (a candidate toolgraph resolved to no tool becomes an `Unresolved` node), a gate-log row a `Call` with the name the model used.
- **Links to the policy graph:** by match, never by parsing. A `DENY_ANCESTOR` or `DENY_DESCENDANT` refusal's `{at, policy}` is linked only when that resource is `GOVERNED_BY` that DENY policy in the store; a `TOOL_NOT_ELIGIBLE` path only when it equals a path rendered from the store in toolgraph 0.4.1's format. A refusal with no evidence (a multi-call turn, a call that did not parse, a tool that is not granted) is a `Call` with no `Evidence`.

Everything the load would reference is checked first against the clone it is written to, and after the load every label and relationship type it writes is counted against what was to be written. A reference that matches nothing, or a count that differs, stops the build before anything is published: `rca` appears only as the finished store, in a rename that replaces nothing (`renameat2(RENAME_NOREPLACE)` on Linux, `renamex_np(RENAME_EXCL)` on macOS; where neither exists the build fails), and an existing `rca` is refused, so a store is built once per run. The run's own store and its checkpoint database are not changed (tested).

Limits:

- A build killed outright leaves its `.rca-<random>` directory in the work directory, and nothing removes it. Two builds of one run at the same time are not kept apart; at most one publishes.
- The request a refusal served is the nearest earlier request along `CAUSED_BY`, and the search rank and eligibility answer are those between that request and the refusal.
- A resource or policy value that toolgraph would display differently from how it is stored (userinfo, a query, percent escapes) stops the build when it lies on a DENY path. The rule is stricter than toolgraph's: it also refuses some values toolgraph 0.4.1 leaves unchanged (`urn%2Fid`, `https://host:443/a`). The demo's store has no such value.
- The build is tested on replays only: the demo's replay is built and checked on every run, and a live run's work directory has not been measured.

The design was measured before it was built ([result](../spikes/results/rca.txt), `spikes/probe_rca.py`).

## Tool search

`search_tools(query, translation?, k=5)` (`preflight/search_server.py`, k ≤ 20) runs one fixed Relate statement through the reader's `read_cypher`: a vector source over the query's embedding and a full-text source over its kiwi tokens, fused by Relate's `COMBINE … USING WRRF`. With `translation`, the same request in the other language (the system prompt asks the model for one, English for a Korean request and Korean for an English one), the statement has four sources, the query's and the translation's embedding and tokens, fused the same way with equal weights. Its documents are one `SearchDoc` per tool that some server exposes, published by the pipeline once per empty graph in a single write transaction (`preflight/search_index.py`; design measured in [spikes/results/search.txt](../spikes/results/search.txt)). Both Relate servers run with the preview feature `RELATE_PREVIEW=hybrid-search`. The README runs the four sources on the committed store with the Relate CLI alone ([Where the data lives](../README.md#where-the-data-lives)): the same indexes, limits and fusion, with the two embeddings read from `demo/query-vectors.json`, and without the condition `search_tools` adds that the index was built by the provider that is searching (`_GUARD` in `preflight/search_index.py`).

- Korean: Relate 1.1.0 indexes whitespace-separated words, so descriptions and queries are both split by kiwi into content morphemes (`사용량을 보여 줘` → `사용량 보이`). English words come out of kiwi whole, except that kiwi cuts some words with a period after them in two (`backups.` → `ba` + `ckups.`), so pieces that touch in the text are joined back first; they are stripped of edge punctuation, lowercased, and Lucene's 33 English stop words are dropped (`List the stale files under a scope, by resource ID.` → `list stale files under scope resource id`). Query terms are lowercased, which keeps Relate's full-text operators (`AND`, `OR`, `NOT`, uppercase only, measured) out of a search; matching is unchanged because the index is lowercased too.
- Embeddings: a live run embeds with OpenAI `text-embedding-3-small` (1536 dimensions). A replay and the tests use the committed fixture [fixtures/embeddings.json](../fixtures/embeddings.json) and never connect; a text with no entry fails, so an index whose fixture lacks a tool description is refused before anything is written. The fixture is `source: recorded`: `scripts/record-embeddings` embedded every text a replay, a test or the recall probe needs (41: the five tool descriptions, every query and every translation) in one request on 2026-11-20, stored as float32. The tests check that the file holds exactly that set (`scripts/record-embeddings --check`), so a new query fails there until it is recorded.
- How well it finds tools ([spikes/results/recall.txt](../spikes/results/recall.txt), from [spikes/probe_recall.py](../spikes/probe_recall.py)): 16 task sentences, 8 Korean and 8 English, each naming the one fixture tool that does it, written before any embedding was recorded ([spikes/recall_cases.yaml](../spikes/recall_cases.yaml)), each with a hand-written translation standing in for the one a live model passes (a model's own will differ). When the sentence is in the same language as its tool's description, vector alone, full-text alone and `search_tools` with or without the translation put the right tool first 8 of 8 times. Across languages (a Korean request for an English description, or the reverse) `search_tools` without a translation puts it first 0 of 8 times (vector alone 2, full-text alone none): of the six Korean requests for an English-described tool, five rank `disk_usage` (the one Korean description) first under the vector source, and full-text only matches documents in the request's language. With the translation it is first 6 of 8 times and in the top 3 8 of 8 (MRR 0.448 → 0.833). The two misses are k2 (`묵은 파일`, translated `old files`: `old` matches no description word, so full-text ties four tools on `files` and goes by key, and the translation's vector puts `archive` just ahead of `list_stale`, 0.712 to 0.706) and k4 (`영구 삭제`: `purge_backups` and `purge` both say `permanently delete`, tie in full-text, and the translation's vector ranks `purge_backups` first). The same bias now also enters through a Korean translation of an English request: in the replay's English thread it puts `disk_usage` first by 0.00002. Lowering the full-text weight instead changes no first place, and the query's and the translation's vector sources fused without full-text do nearly as well as all four sources (6 of 8 first, 7 of 8 in the top 3) ([spikes/results/crosslang.txt](../spikes/results/crosslang.txt), from [spikes/probe_crosslang.py](../spikes/probe_crosslang.py)). Five tools are evidence about this demo, not a benchmark, and the translation weights were not tuned on these cases.
- Before this index, the A milestone searched a plain full-text index over the English descriptions; Relate has no stemming (`file` does not find `files`), which is why the English descriptions share the words `stale` and `files` ([measured then](../spikes/results/fulltext-terms.txt); that probe was removed with the index).

## Live runs

API keys are needed only for live agent runs and for re-recording the embedding fixture: `ANTHROPIC_API_KEY` for the model, and `OPENAI_API_KEY` for the search embeddings of a live run and for `scripts/record-embeddings`. Put them in `.env` at the repository root (`ANTHROPIC_API_KEY=...`, one per line, then `chmod 600 .env`). They are read from that file only, never from the shell.

A live run (`.venv/bin/python -I -m demo --live "clean up stale temp files under data"`) uses Claude (`claude-opus-5-5`, server-side refusal fallback on) through `ChatAnthropic` and OpenAI embeddings for the search index and `search_tools`, with both keys read from `.env` as above. The OpenAI key goes to the `search_tools` process and the indexing step only. With `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` (an `https` URL, or `http` to `localhost` for a self-hosted Langfuse on the same machine, refused while any proxy is configured) in `.env` as well, the run is traced in Langfuse (`demo/tracing.py`): the credentials are checked first and a refused or unreachable Langfuse stops the run before anything else starts; the values go to the client's constructor, and a traced run refuses to start while any `LANGFUSE_*` or `OTEL_*` is set in the shell (the SDK and OpenTelemetry would still read some of their settings there). A replay is never traced and never loads the Langfuse SDK. Live runs so far (one on 2026-11-19, two on 2026-11-20, one of them with a Korean task) were traced against a self-hosted Langfuse ([devlog](devlog.md)); in the Korean one the model passed a `translation` on its own.

## Running the servers by hand

The demo starts its own servers. To explore with toolgraph against a long-lived store instead, start the servers in one terminal (Ctrl-C stops them):

```sh
scripts/up.sh
```

This serves one store, `.relate/store`, through two Relate processes:

| process | surface | options | used by |
|---|---|---|---|
| writer | Bolt `bolt://127.0.0.1:17687` | `--no-safe --max-traversal-depth 32` | toolgraph, indexing, the execution gate |
| reader | MCP `http://127.0.0.1:17475/mcp` | `--read-only=live --safe --max-traversal-depth 32` | the agent |

The reader exposes only `read_cypher` and `get_schema`, refuses unbounded reads, and follows the writer's commits ([measured](../spikes/results/split-servers.txt)). The writer runs without `--safe` because safe mode applies to every surface of a process and refuses toolgraph's own unbounded reads. The user is `neo4j`; the password is generated once into `.relate/auth` (mode 0600) and handed to both servers in the environment, never on a command line.

In another terminal:

```sh
scripts/tg init-schema
scripts/tg doctor          # expect: Overall status: HEALTHY
```

`scripts/tg` runs toolgraph with an environment built from an allowlist, so variables in your shell or a `.env` in the working directory cannot point it elsewhere.

## Conformance

```sh
scripts/conformance.sh <scratch-dir>
```

Runs toolgraph v0.4.1's Neo4j-path test suite against a Relate writer over Bolt. Current result: 386 passed, 2 failed, and the two failures are exactly the ones listed in [conformance/expected-failures.txt](../conformance/expected-failures.txt) ([measured](../spikes/results/conformance.txt)).

## Known limits (measured, Relate CLI v1.1.0)

- Hybrid search is a Relate preview feature (`RELATE_PREVIEW=hybrid-search`); its syntax or scores may change in a later release.
- The search index is published once per empty graph (`preflight/search_index.py`); publishing again into the same graph is refused, so a change to the tools needs a new store or `toolgraph reset`.
- A live run cannot tell when OpenAI's output changes under the same model id: the index and `search_tools` record `live:text-embedding-3-small:1536`, not a digest of the vectors. A replay is pinned by the fixture's SHA-256.
- Cross-language search depends on the model passing a `translation` (see [Tool search](#tool-search)): without one, Korean requests rank the only Korean description first. With one, a Korean translation of an English request can pull that description up instead (the replay's English thread).
- Relate's Bolt surface does not enforce READ access mode; the agent never gets Bolt access.
- `--max-traversal-depth` refuses explicit bounds above N (`*1..33` with N=32) but admits unbounded `*`, also under `--safe`.
- `serve --help` lists no query time limit (only HTTP header and body deadlines); a 20-million-row `UNWIND` read ran to completion in about 3 s on both servers.
- `LOAD CSV FROM 'file:///etc/hosts'` was refused on both servers: the writer answered "LOAD CSV file unavailable", the reader's `read_cypher` "Only MATCH queries are allowed".

See [spikes/results/server-options.txt](../spikes/results/server-options.txt).

### The gap between a verdict and the execution

The gate decides in separate requests (toolgraph's tool-level check, the argument check, a toolgraph recheck of the graph generation) and the fixture server executes in another. A change to the graph after the recheck and before the server acts would not be seen. The demo and the replay close that gap only by owning their store: each run starts its own Relate store and servers with a new password, and nothing writes the graph once the agent starts. Running the gate against a store that other clients write to at the same time is not supported.

### Resource containment and toolgraph 0.4.1

toolgraph 0.4.1 has no containment relation. This repo writes `(:Resource)-[:CONTAINS]->(:Resource)` from [fixtures/resources.yaml](../fixtures/resources.yaml) right after `ingest-manifest` (`preflight/containment.py`), and the argument gate reads it. Measured in [spikes/results/containment.txt](../spikes/results/containment.txt):

- The edges survive `ingest-manifest` and `crawl`; `reset --yes` removes them, and the gate then reads the graph as not fresh. `doctor` stays HEALTHY.
- toolgraph's own queries do not follow `CONTAINS`. A DENY on `data-protected` does not make `check-access` refuse a tool that writes `root`; `blast-radius` reports `impacted: []` for that resource and policy, and `orphan-policies` lists both DENY policies. Only the argument gate applies inherited DENY.
- Resources that exist only for containment stay in the graph after the manifest stops naming them, and count in `crawl`'s resource total.
- The gate looks at most 16 hops up or down; the table loader refuses deeper trees.
