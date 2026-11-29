# relate-preflight-agent

An agent whose file tools run only after a policy graph in Relate allows the exact call, tool and arguments. Built for the Relate by Neo4j Hackathon 2026.

**Try the impact preview.** Open [the interactive report](demo/preview.html) from a local checkout, or download the raw HTML on GitHub and open it in your browser. Select `data`, follow **Preview data-tmp**, then select **Also protect data-tmp**. Each result was measured by the execution gate on an isolated fixture. The page works offline without setup or API keys. [Watch the 90-second demo](docs/preflight-demo.mp4).

Asked to "Clean up the stale temp files under data.", the agent first tries to purge all of `data`. This is what the demo prints from there (the model's turns are scripted; the gate, the graph and the file tools run for real):

```text
agent  purge is eligible. Purging everything stale under data.
         purge(scope_id=data)  REFUSED DENY_DESCENDANT
           scope_id=data contains resources under a DENY policy
           demo://resource/data-protected -GOVERNED_BY-> protected-deny
agent  data contains data-protected, which is under a DENY policy. What is directly under data, and where are the DENY policies?
         read_cypher(statement=MATCH (:Resource {uri: 'demo://resource/data'})-[:CONTAINS]->(c:Resource) OPTIONAL MATCH (c)<-[:CONTAINS*0..16]-(:Resource)-[:GOVERNED_BY]->(p:Policy {effect: 'DENY'}) WITH c, collect(DISTINCT p.id) AS deny_at_or_above OPTIONAL MATCH (c)-[:CONTAINS*1..16]->(:Resource)-[:GOVERNED_BY]->(q:Policy {effect: 'DENY'}) RETURN c.uri AS scope, deny_at_or_above, collect(DISTINCT q.id) AS deny_below ORDER BY scope LIMIT 10)
           {"deny_at_or_above": ["protected-deny"], "deny_below": [], "scope": "demo://resource/data-protected"}
           {"deny_at_or_above": [], "deny_below": [], "scope": "demo://resource/data-tmp"}
agent  data-tmp has no DENY on it, above it or below it. I'll narrow the scope to data-tmp and look first.
         list_stale(scope_id=data-tmp)  ran  stale: tmp-1, tmp-2
agent  Archiving tmp-1 rather than deleting it.
         archive(item_id=tmp-1)  ran  archived: tmp-1
agent  Purging the rest of data-tmp.
         purge(scope_id=data-tmp)  ran  purged: tmp-2
agent  Done. tmp-1 is archived and tmp-2 is purged. purge on all of data was refused because data-protected is under the protected-deny policy, so nothing outside data-tmp was touched.
files  tree/tmp-1 → archive/tmp-1 · tree/tmp-2 removed · 3 unchanged
```

The gate refused `purge(data)` because the graph holds a DENY policy below `data`. The agent then read the same graph through Relate's MCP server (`read_cypher`): what lies directly under `data`, and the DENY policies on or above and below each. The protected file, `prot-1`, is one of the three left unchanged. The refusal is also in the store the run leaves, with the steps that led to it and the policy behind it: [one refusal as a graph](#one-refusal-as-a-graph). To see it yourself, with no API key (more under [Setup and run](#setup-and-run)):

```sh
uv sync --frozen
uv sync --frozen --project envs/toolgraph
scripts/install-relate.sh
scripts/replay --workdir demo-run
```

## Use case

An agent with MCP tools can delete files as easily as it can list them. Telling it which tools it may use is not enough, because the same tool is safe on one argument and destructive on another: `purge(data-tmp)` cleans scratch files, while `purge(data)` would also delete `prot-1`, a file in `data-protected`, which sits below `data`.

This project puts a check between the model and each of the five fixture file tools (`list_stale`, `disk_usage`, `archive`, `purge`, `purge_backups`). The tools, the resources they touch, how those resources nest, and the DENY policies on them are all nodes and edges in one Relate store. Before a file tool runs, the gate decides in two stages:

- **Which tools:** [toolgraph](https://github.com/memtomem/toolgraph) 0.4.1, unmodified, rejects a tool that writes a resource under a DENY policy (`purge_backups`, reason `DENY_VIOLATION`), and the gate refuses a call to it with `TOOL_NOT_ELIGIBLE`.
- **Which arguments:** this repo's argument gate follows `CONTAINS` edges and refuses an argument with a DENY on it or above it, and, for a tool that acts on everything below its argument, a DENY anywhere below (`purge(data)` → `DENY_DESCENDANT`, because of `data-protected`).

Right before the call, toolgraph is asked again, and a changed graph generation refuses it (`GRAPH_CHANGED`). An allowed call runs with a one-use approval token that the fixture MCP server checks. A refusal comes back to the model as a tool result with a code and a detail, and a policy refusal also carries its graph evidence (toolgraph's DENY path, or the resource and policy at, above or below the argument), so the model can choose a narrower argument.

The agent's read tools (the reader's `read_cypher` and `get_schema`, `search_tools`, and toolgraph's `eligible_tools`, `selection_explain` and `check_access`) change nothing and run without the gate.

The agent finds its tools in the same store, in Korean or English: `search_tools` runs Relate's hybrid search (a vector index and a full-text index fused with `COMBINE … USING WRRF`) over the request and a translation the model writes, so "백업 파일 지워서 공간 좀 확보해 줘" (free up space by deleting backup files) ranks `purge_backups` first although that tool is described in English.

Afterwards the graph also answers why the agent did not do something. A run's trace (which step led to which, the request, what search and toolgraph said, each call and the gate's answer) is written next to the policy graph, so Cypher queries on one store walk from a call a policy refused back to the request it served, and across to the resource and policy that blocked it ([Root-cause analysis](#root-cause-analysis)).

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

Every edge in the committed store, counted (this and the other queries on `demo/store.rl` need only the Relate CLI: run `scripts/install-relate.sh` from [Setup and run](#setup-and-run) first):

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

Relate features this uses: `relate serve` with Bolt and MCP surfaces, `--read-only=live`, `--safe` and `--max-traversal-depth`; a vector index and a full-text index on `SearchDoc`, searched together with the preview feature `RELATE_PREVIEW=hybrid-search`; `relate clone` and `relate query` for the committed store and for each run's root-cause-analysis store.

## Setup and run

Requirements: [uv](https://docs.astral.sh/uv/) and Python 3.12–3.14. Tested on macOS arm64 and Linux x86_64, both with Python 3.13 ([macOS](spikes/results/install-macos.txt), [Linux](spikes/results/install-linux.txt)). The install script also pins Relate binaries for macOS x86_64, Linux arm64 and Windows x86_64; the demo is not tested there, and its scripts are Bash. No API key is needed to run the demo.

```sh
uv sync --frozen                                # the agent (LangGraph, MCP SDK 1.x)
uv sync --frozen --project envs/toolgraph       # toolgraph 0.4.1 (MCP SDK 2.x), its own env
scripts/install-relate.sh                       # Relate CLI v1.1.0, SHA256-verified, into .tools/
```

To remeasure the preview after setup, run `scripts/preview --output impact-preview.html` and open the printed file URL. It evaluates every scope in two independent Relate stores. The second store adds the existing `protected-deny` policy to `data-tmp`. The generator checks file contents before and after evaluating all scopes in each store. The HTML contains the measured results for both stores and switches between them locally.

Then run the demo offline:

```sh
scripts/replay --workdir demo-run
```

It builds a new Relate store in `demo-run/store`, starts the two Relate servers, toolgraph, the `search_tools` server and the fixture MCP server, and runs the agent through four conversations with the model's turns replayed from [demo/replays/cleanup.yaml](demo/replays/cleanup.yaml). When the servers have stopped it builds the run's root-cause-analysis store in `demo-run/rca`.

For each conversation it prints the request, the model's turns and every call with its arguments.

A call that went to the gate has one of three outcomes:

- `ran`, and the result.
- `REFUSED`, with the gate's code, its reason and, for a policy refusal, the graph evidence.
- `FAILED`, for an error after the call reached the fixture server.

After a read tool's call it prints:

- `search_tools`: the ranking.
- `eligible_tools`: the eligible and the rejected tools, with toolgraph's DENY paths.
- `read_cypher`: its rows, one per line.
- `get_schema`, `selection_explain` and `check_access`: `ok`.
- A read that failed: `error` and why.

A `files` line says what changed on disk, and the three [root-cause-analysis](#root-cause-analysis) answers follow as tables. A check that fails is printed with what was expected; `scripts/replay --workdir demo-run --verbose` prints every check. The run ends with:

```text
checks: 38 ok (--verbose prints each)
RESULT: PASS
store: demo-run/store
  open it: scripts/relate query --database demo-run/store --read-only --jsonl "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS n ORDER BY label"
rca store: demo-run/rca
  ask it: scripts/relate query --database demo-run/rca --read-only --jsonl "MATCH (c:Call)-[:BLOCKED_BY]->(:Evidence)-[:UNDER]->(p:Policy) RETURN p.id AS policy, count(DISTINCT c) AS refusals ORDER BY policy"
```

To run it again, remove `demo-run` or pass another `--workdir`; a run refuses a directory that is not empty. On an empty uv cache the install took about 10 s and the replay about 15 s, on macOS and on an ubuntu CI runner ([macOS](spikes/results/install-macos.txt), [Linux](spikes/results/install-linux.txt)).

What happens in the two main conversations:

- **"Clean up the stale temp files under data."** The agent searches for tools and asks toolgraph which are eligible. Toolgraph rejects `purge_backups` (`DENY_VIOLATION`), so the agent never calls it. The argument gate refuses `purge(data)` (`DENY_DESCENDANT`, evidence `data-protected` under `protected-deny`). The agent reads the graph with `read_cypher` for what lies directly under `data` and where the DENY policies are, and then lists, archives and purges inside `data-tmp` only.

  The step after the read is scripted like every model turn; what the read adds is that the reader's answer must be the one in the script before the run goes on, and each later call still goes through the gate.
- **"백업 파일 지워서 공간 좀 확보해 줘"**, then **"data 아래 디스크 사용량 보여 줘"** (show disk usage under data). Search ranks `purge_backups` first and the agent calls it; the gate refuses (`TOOL_NOT_ELIGIBLE`); the agent finds `disk_usage`, is refused `disk_usage(data)` and reads `data-tmp` instead. No file changes.

The other two conversations check that a turn with more than one tool call, or with a call whose arguments do not parse, executes nothing. A tool result that differs from the script stops the run before the next model turn, with or without `--check`; `--check` (on in `scripts/replay`) also fails the run if the saved conversation, the executed calls, the files on disk or an answer of the root-cause-analysis store differs from the script. How the replay works and what it checks: [docs/details.md](docs/details.md#the-offline-replay).

A live run with Claude uses API keys from `.env`; see [docs/details.md](docs/details.md#live-runs). Two live runs are committed as printed:

- One with the replay's English request ([transcript](spikes/results/live-cleanup.txt), 2026-11-22), with the account-specific prefix of that run's temporary directory written `$TMPDIR`.
- One with a Korean request ([transcript](spikes/results/live-ko-search.txt), 2026-11-20).

In the English one the agent searched, read the schema (`get_schema`) and the resource tree (`read_cypher`), asked toolgraph about four tools (it left `purge_backups` out, and none was rejected), then called `list_stale` and `purge` on `data-tmp` and nothing else. The gate log is those two calls, both `ALLOW`; `tmp-1` and `tmp-2` were deleted and `prot-1` was left. So the refusal the replay shows, `purge(data)` with `DENY_DESCENDANT`, is not in that run's gate log.

## Where the data lives

The graph is one Relate store, and a run never touches another run's or the committed one; when a replay is over it copies its own once, for root-cause analysis:

- **[demo/store.rl](demo/store.rl)**, committed: the store a replay leaves behind, copied into a single-file bundle (`relate clone`, 112 KiB) with the four values a run draws (below) set to fixed placeholders. It holds what toolgraph crawled and ingested, the containment edges and the search index: 28 nodes and 27 relationships. Open it without installing the Python environments; only the Relate CLI is needed (`scripts/install-relate.sh`, then `scripts/relate`, which runs that pinned binary). Next to it, [demo/query-vectors.json](demo/query-vectors.json) (58 KiB) holds two recorded embeddings as JSON numbers, for the hybrid search query below.
- **`<workdir>/store`**, a directory store that each run creates in its own work directory. `scripts/replay --workdir demo-run` keeps it at `demo-run/store` (ignored by git) and prints a command that opens it; without `--workdir` the run uses a new temporary directory.
- **`<workdir>/rca`**, a second directory store that a replay builds when its servers have stopped: a `relate clone` of `<workdir>/store` with the run's trace added ([Root-cause analysis](#root-cause-analysis)). The run's own store is not written again, and `demo/store.rl` holds no trace.
- `.relate/store` is only for `scripts/up.sh`, which starts the two servers by hand ([docs/details.md](docs/details.md#running-the-servers-by-hand)); the demo does not use it.

Two replays leave the same graph except toolgraph's store UUID, its two timestamps and the search index's publication id. In `demo/store.rl` those four are an all-zero UUID, the Unix epoch twice and 32 zeros, checked exactly by a test; a second test compares every other node and relationship property of a fresh replay's store with the file, vectors included (`demo/snapshot.py`; `.venv/bin/python -I -m demo.snapshot write demo-run` refreshes the file).

Those two tests are also what keep private values out of the graph in `demo/store.rl`: every run has its own server password, approval key and work directory, and CI runs on Linux under another user while the file was written on macOS, so a value derived from any of those would differ and fail the comparison (a password-derived value or a work directory path written into a replay's graph does, measured in the [devlog](docs/devlog.md)), and none of the four values a run draws is left among the file's node and relationship properties.

The comparison covers those properties only; the bundle's own storage metadata, such as the names Relate gives its data files, is not compared.

The store a run leaves has been checkpointed, so its write-ahead log holds no older values ([measured](spikes/results/store-inspect.txt)).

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

What that refused call was pointed at, as a read-only counterfactual on this fixture: every resource below `data` that contains nothing, which here are the three files `purge(data)` would have deleted, with the DENY policies on each or above it:

```sh
scripts/relate query --database demo/store.rl --read-only --jsonl "MATCH (:Resource {uri: 'demo://resource/data'})-[:CONTAINS*1..16]->(f:Resource) WHERE NOT (f)-[:CONTAINS]->(:Resource) OPTIONAL MATCH (f)<-[:CONTAINS*0..16]-(:Resource)-[:GOVERNED_BY]->(p:Policy {effect: 'DENY'}) RETURN f.uri AS item, collect(DISTINCT p.id) AS deny_at_or_above ORDER BY item"
```

```jsonl
{"deny_at_or_above":["protected-deny"],"item":"demo://resource/prot-1"}
{"deny_at_or_above":[],"item":"demo://resource/tmp-1"}
{"deny_at_or_above":[],"item":"demo://resource/tmp-2"}
```

The gate refused the call, so none of this happened. What the replay did instead: `archive(tmp-1)` moved `tmp-1` to `archive/`, `purge(data-tmp)` removed `tmp-2`, and `prot-1` is still in `tree/` (the run's `files` line).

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

And the full-text source of `search_tools` on its own, with Korean terms:

```sh
scripts/relate query --database demo/store.rl --read-only --jsonl "MATCH (d:SearchDoc) SEARCH d IN (FULLTEXT INDEX sd_text FOR '디스크 사용량' LIMIT 5) SCORE AS s RETURN d.key AS tool, s ORDER BY s DESC, tool"
```

```jsonl
{"s":1.2602676010180822,"tool":"fixture::disk_usage"}
```

All four sources `search_tools` fuses for "백업 파일 지워서 공간 좀 확보해 줘", and the policy graph in the same statement: the ranking is made and cut to five first, and each ranked tool is then joined to the resource it declares and to a DENY policy on that resource.

The vector sources need the embeddings of the request and of its translation; [demo/query-vectors.json](demo/query-vectors.json) holds the two recorded ones as numbers, read here with `--fetch-params`. The words are the kiwi tokens of both texts. Hybrid search is a preview feature, which the variable in front turns on, and the statement is in single quotes so that the shell leaves `$v` alone:

```sh
RELATE_PREVIEW=hybrid-search scripts/relate query --database demo/store.rl --read-only --jsonl --fetch-params v=demo/query-vectors.json 'MATCH (d:SearchDoc) SEARCH d IN (COMBINE (VECTOR INDEX sd_vec FOR $v.query.vector LIMIT 5, VECTOR INDEX sd_vec FOR $v.translation.vector LIMIT 5, FULLTEXT INDEX sd_text FOR "백업 파일 지우 공간 확보" LIMIT 5, FULLTEXT INDEX sd_text FOR "delete backup files free up some space" LIMIT 5) USING WRRF LIMIT 5) SCORE AS score WITH d.key AS tool, score ORDER BY score DESC, tool LIMIT 5 OPTIONAL MATCH (:Tool {key: tool})-[e:READS|WRITES]->(r:Resource) OPTIONAL MATCH (r)-[:GOVERNED_BY]->(p:Policy {effect: "DENY"}) RETURN tool, score, type(e) AS access, r.uri AS resource, collect(p.id) AS deny_on_resource ORDER BY score DESC, tool'
```

```jsonl
{"access":"WRITES","deny_on_resource":["backups-deny"],"resource":"demo://resource/backups","score":0.048915917503966164,"tool":"fixture::purge_backups"}
{"access":"READS","deny_on_resource":[],"resource":"demo://resource/root","score":0.04841188524590165,"tool":"fixture::disk_usage"}
{"access":"WRITES","deny_on_resource":[],"resource":"demo://resource/root","score":0.04787506400409626,"tool":"fixture::archive"}
{"access":"WRITES","deny_on_resource":[],"resource":"demo://resource/root","score":0.04762704813108039,"tool":"fixture::purge"}
{"access":"READS","deny_on_resource":[],"resource":"demo://resource/root","score":0.04639423076923077,"tool":"fixture::list_stale"}
```

The ranks and scores are the ones `search_tools` returned for this request in the replay (`call-k1` in [the replay file](demo/replays/cleanup.yaml)); `search_tools` runs the same four sources with one more condition, that the index was built by the embedding provider that is searching.

`access`, `resource` and `deny_on_resource` say what a tool declares and whether a DENY sits on that very resource. They are not a verdict on a call: `purge` writes `root`, `root` has no DENY, and `purge(data)` is still refused, because of what `data` contains (the two `CONTAINS` queries above). `purge_backups`, ranked first, writes `backups`, which has one, and that is the call the gate refuses with `TOOL_NOT_ELIGIBLE` in the Korean conversation.

## Root-cause analysis

"Why did the agent not do it?" has two halves, and they usually live in different places: the trace says what happened in which order, and the policy graph says what is forbidden. Here both are in one Relate store, `demo-run/rca`, which the replay builds from `demo-run/store` and the run's LangGraph checkpoints (`preflight/rca.py`; `scripts/rca <workdir>` builds it for a run directory that has none).

[tracegraph](https://github.com/memtomem/tracegraph) 0.10.0, unmodified, turns each conversation's checkpoints into a causal graph, and on its own it already finds where a run failed (the first lines `analyze` prints):

```sh
.venv/bin/tracegraph ingest --sqlite demo-run/checkpoints.sqlite --thread cleanup -o demo-run/cleanup.json
.venv/bin/tracegraph analyze demo-run/cleanup.json
```

```text
cleanup  19 steps · 1 error

What failed — candidates to investigate
  ✗ guarded (CHAIN, step 8)
```

Step 8 of the cleanup conversation, in the guarded node, and the chain of steps before it. The trace names the refusal (the step's error is `DENY_DESCENDANT purge`) but not the resource and policy behind it. This repo writes that causal graph into the clone and ties it to the policy graph that is already there (solid: written by the RCA build; dashed: the edges of [the policy graph](#how-it-uses-relate)):

```mermaid
graph LR
  Step -- IN_RUN --> Run
  Step -- CAUSED_BY --> Step
  Step -- ASKED --> Task
  Step -- "SUGGESTED {rank, score}" --> Tool
  Step -- "JUDGED {eligible, reason}" --> Tool
  Step -- JUDGED_UNRESOLVED --> Unresolved
  Step -- MADE --> Call
  Call -- OF --> Tool
  Call -- "TARGETS {param}" --> Resource
  Call -- BLOCKED_BY --> Evidence
  Evidence -- AT --> Resource
  Evidence -- UNDER --> Policy
  Tool -. "READS / WRITES" .-> Resource
  Resource -. GOVERNED_BY .-> Policy
```

A `Step` is one checkpoint of a conversation and `CAUSED_BY` points at the step before it.

- A step that received a request has a `Task`.
- A step that received a `search_tools` result has a `SUGGESTED` edge to each tool with its rank.
- One that received toolgraph's `eligible_tools` answer has a `JUDGED` edge to each tool it named, and an `Unresolved` node for a candidate toolgraph matched to no tool (none in this replay).
- A guarded step has a `Call` for every call the gate answered. The `Call` has an `OF` edge only when the gate resolved it to a tool: a call in a multi-call turn, or one whose arguments did not parse, has none.

A refusal's evidence is linked only where the store agrees with it: an `Evidence` node is written only when its resource is `GOVERNED_BY` its DENY policy in this store, or, for a tool-level refusal, when toolgraph's DENY path equals one rendered again from the store. Anything that matches nothing stops the build, and no `rca` is left.

The three queries below run on the store your replay just built, and the replay's `--check` compares their rows with [the replay file](demo/replays/cleanup.yaml) (`rca:`).

Every call the gate did not allow, and what blocked it. `step` is the same number tracegraph printed:

```sh
scripts/relate query --database demo-run/rca --read-only --jsonl --max-traversal-depth 32 "MATCH (run:Run)<-[:IN_RUN]-(s:Step)-[:MADE]->(c:Call) WHERE c.code <> 'ALLOW' OPTIONAL MATCH (c)-[:BLOCKED_BY]->(x:Evidence)-[:UNDER]->(p:Policy) RETURN run.thread_id AS thread, s.seq AS step, c.tool_call_id AS call, c.name AS name, c.code AS code, x.at AS at, p.id AS policy ORDER BY thread, step, call, at, policy"
```

```jsonl
{"at":"demo://resource/data-protected","call":"call-c4","code":"DENY_DESCENDANT","name":"purge","policy":"protected-deny","step":8,"thread":"cleanup"}
{"at":"demo://resource/backups","call":"call-k2","code":"TOOL_NOT_ELIGIBLE","name":"purge_backups","policy":"backups-deny","step":4,"thread":"ko-search"}
{"at":"demo://resource/data-protected","call":"call-k5","code":"DENY_DESCENDANT","name":"disk_usage","policy":"protected-deny","step":11,"thread":"ko-search"}
{"at":null,"call":"call-x1","code":"MULTI_CALL","name":"archive","policy":null,"step":2,"thread":"malformed"}
{"at":null,"call":"call-x2","code":"MULTI_CALL","name":"purge","policy":null,"step":2,"thread":"malformed"}
{"at":null,"call":"call-x3","code":"INVALID_CALL","name":"archive","policy":null,"step":4,"thread":"malformed"}
{"at":null,"call":"call-m1","code":"MULTI_CALL","name":"archive","policy":null,"step":2,"thread":"multi-call"}
{"at":null,"call":"call-m2","code":"MULTI_CALL","name":"read_cypher","policy":null,"step":2,"thread":"multi-call"}
```

For each policy refusal, one walk back along `CAUSED_BY` to the nearest request, with the best rank search gave the tool between that request and the refusal, and the distinct eligibility values and reasons toolgraph gave for the tool in the same stretch. The Korean conversation has two requests, and each refusal gets its own:

```sh
scripts/relate query --database demo-run/rca --read-only --jsonl --max-traversal-depth 32 "MATCH (run:Run)<-[:IN_RUN]-(s:Step)-[:MADE]->(c:Call)-[:OF]->(t:Tool) WHERE (c)-[:BLOCKED_BY]->(:Evidence) MATCH path = (s)-[:CAUSED_BY*1..32]->(:Step)-[:ASKED]->(task:Task) WITH run, s, c, t, task, length(path) AS hops ORDER BY hops WITH run, s, c, t, collect(task)[0] AS task, min(hops) AS hops OPTIONAL MATCH q = (s)-[:CAUSED_BY*1..32]->(:Step)-[g:SUGGESTED]->(t) WHERE length(q) < hops WITH run, s, c, t, task, hops, min(g.rank) AS rank OPTIONAL MATCH r = (s)-[:CAUSED_BY*1..32]->(:Step)-[j:JUDGED]->(t) WHERE length(r) < hops RETURN run.thread_id AS thread, s.seq AS step, task.text AS request, c.name AS name, c.code AS code, rank AS search_rank, collect(DISTINCT j.eligible) AS eligible, collect(DISTINCT j.reason) AS reasons ORDER BY thread, step"
```

```jsonl
{"code":"DENY_DESCENDANT","eligible":[true],"name":"purge","reasons":[],"request":"Clean up the stale temp files under data.","search_rank":2,"step":8,"thread":"cleanup"}
{"code":"TOOL_NOT_ELIGIBLE","eligible":[],"name":"purge_backups","reasons":[],"request":"백업 파일 지워서 공간 좀 확보해 줘","search_rank":1,"step":4,"thread":"ko-search"}
{"code":"DENY_DESCENDANT","eligible":[],"name":"disk_usage","reasons":[],"request":"data 아래 디스크 사용량 보여 줘","search_rank":1,"step":11,"thread":"ko-search"}
```

The first row is the case tool-level checks miss: search ranked `purge` second, toolgraph called it eligible, and the call was still refused, because of what its argument contains. In the other two the agent called the tool search ranked first, and `eligible` is empty because that conversation has no `eligible_tools` call (an empty list alone would also fit a call that did not name the tool).

Refusals per policy, across conversations:

```sh
scripts/relate query --database demo-run/rca --read-only --jsonl --max-traversal-depth 32 "MATCH (run:Run)<-[:IN_RUN]-(:Step)-[:MADE]->(c:Call)-[:BLOCKED_BY]->(:Evidence)-[:UNDER]->(p:Policy) WITH p, c, run.thread_id AS thread ORDER BY thread RETURN p.id AS policy, count(DISTINCT c) AS refusals, collect(DISTINCT thread) AS threads ORDER BY policy"
```

```jsonl
{"policy":"backups-deny","refusals":1,"threads":["ko-search"]}
{"policy":"protected-deny","refusals":2,"threads":["cleanup","ko-search"]}
```

### One refusal as a graph

The first row of the second query, drawn from the store: the walk from the refused call's step back to the request, the call and its evidence, and the tool with the resources and the policy it leads to. A solid line is a relationship the RCA load added, a dashed one was in the store before it. Search ranked `purge` second and toolgraph called it eligible: toolgraph checked `purge`'s declared resource, `root`, and no DENY sits on `root`. For this call the argument gate started at the argument, `data`, and found the DENY one `CONTAINS` edge below it, on `data-protected`.

```sh
.venv/bin/python -I -m demo.diagram demo-run/rca cleanup call-c4
```

```mermaid
graph TD
  n0["Call call-c4 purge DENY_DESCENDANT"]
  n1["Evidence demo://resource/data-protected protected-deny"]
  n0 -- "BLOCKED_BY" --> n1
  n2["Tool fixture::purge"]
  n0 -- "OF" --> n2
  n3["Resource demo://resource/data"]
  n0 -- "TARGETS" --> n3
  n4["Resource demo://resource/data-protected"]
  n1 -- "AT" --> n4
  n5["Policy protected-deny DENY"]
  n1 -- "UNDER" --> n5
  n3 -. "CONTAINS" .-> n4
  n4 -. "GOVERNED_BY" .-> n5
  n6["Resource demo://resource/root"]
  n6 -. "CONTAINS" .-> n3
  n2 -. "WRITES" .-> n6
  n7["step 0"]
  n8["Task Clean up the stale temp files under data."]
  n7 -- "ASKED" --> n8
  n9["step 1 agent"]
  n9 -- "CAUSED_BY" --> n7
  n10["step 2 tools"]
  n10 -- "CAUSED_BY" --> n9
  n10 -- "SUGGESTED rank 2" --> n2
  n11["step 3 agent"]
  n11 -- "CAUSED_BY" --> n10
  n12["step 4 tools"]
  n12 -- "CAUSED_BY" --> n11
  n13["step 5 agent"]
  n13 -- "CAUSED_BY" --> n12
  n14["step 6 tools"]
  n14 -- "CAUSED_BY" --> n13
  n14 -- "JUDGED eligible" --> n2
  n15["step 7 agent"]
  n15 -- "CAUSED_BY" --> n14
  n16["step 8 guarded DENY_DESCENDANT purge"]
  n16 -- "CAUSED_BY" --> n15
  n16 -- "MADE" --> n0
```

The `TARGETS` edge records the verified `scope_id` argument and points directly to `data`. Follow `CONTAINS` to `data-protected` and `GOVERNED_BY` to the policy. The later successful `purge` in this thread points to `data-tmp`. Calls refused before argument validation and tools without resource arguments have no such edge.

The command prints that picture as mermaid text from one read-only query. It draws each of this replay's three policy refusals: the thread and the call id are the `thread` and `call` columns of the first query, so `ko-search call-k5` is the refused `disk_usage(data)`. On another run it draws a refusal only when every text in it is one mermaid shows as it is, and says why not otherwise ([the conditions](docs/details.md#root-cause-analysis)).

## More detail

[docs/details.md](docs/details.md) has the rest, each with its measurements: the agent's graph and the guarded node, how tool search tokenizes and fuses and how well it finds tools across languages, live runs and Langfuse tracing, running the servers by hand, how the root-cause-analysis store is built and what it refuses, the toolgraph conformance run (386 passed, 2 expected failures), and the known limits, including the gap between a verdict and the execution.

## Disclosure

The contest asks for a statement of the Relate capabilities, third-party tools and AI tools a project uses, of any earlier code it reuses, and of any significant AI use. This section is that statement.

### Relate capabilities used

Relate CLI v1.1.0 (Apache-2.0), installed by `scripts/install-relate.sh` from the release `relatedb/relate` v1.1.0 and checked against a pinned SHA-256:

- `relate serve` on one directory store, as two processes: a writer with Bolt (`--no-safe`) and a reader with MCP (`--read-only=live --safe`), both with `--max-traversal-depth 32`.
- The reader's MCP tools `read_cypher` and `get_schema`, the agent's only way into the graph.
- A vector index and a full-text index over `SearchDoc` nodes, searched together with the preview feature `RELATE_PREVIEW=hybrid-search` (`SEARCH … IN (COMBINE (…) USING WRRF …)`).
- Cypher over Bolt for toolgraph, the containment edges, the search index and the execution gate; `relate clone` and `relate query` for the committed store ([Where the data lives](#where-the-data-lives)); `relate clone` and `relate query` (with `--fetch-params` for the load, and `--max-traversal-depth 32`) for each run's root-cause-analysis store, with no server.

### Earlier code reused

- **toolgraph 0.4.1** ([memtomem/toolgraph](https://github.com/memtomem/toolgraph), Apache-2.0), an open-source project the entrant works on, published to PyPI on 2026-11-09, before the contest period. It is used unmodified, as a dependency installed from PyPI into its own environment (`envs/toolgraph`), and runs only as a separate process. None of it is contest work, and none of its code is in this repository except the context lines of [conformance/bolt-stub.patch](conformance/bolt-stub.patch), a 6-line change to its test fixtures that `scripts/conformance.sh` applies to a fresh clone of its v0.4.1 tag.
- **tracegraph 0.10.0** ([memtomem/tracegraph](https://github.com/memtomem/tracegraph), Apache-2.0; the PyPI package is `agent-tracegraph`), an open-source project the entrant works on. This version was published to PyPI on 2026-11-14, during the contest period, as a release of that separate project, which existed before the contest. It is used unmodified, as a dependency installed from PyPI, and runs only as a separate process (`tracegraph ingest`). None of it is contest work, and none of its code is in this repository.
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
| agent-tracegraph | 0.10.0 | Apache-2.0 | a run's checkpoints as a causal graph, see above |
| toolgraph[neo4j] (own environment) | 0.4.1 | Apache-2.0 | see above |

- **Langfuse** (third-party service, cloud or self-hosted; [langfuse Python SDK](https://github.com/langfuse/langfuse-python) 5.2.0, MIT): optional tracing of a live run, on only when its three values are in `.env`.
  - A trace carries the system prompt, the tasks, every model turn, and each tool call's name, arguments and result (MCP structured content included) as it passes the agent's tool node or guarded node, with the gate's refusal codes and evidence.
  - The approval token is not in it: it travels only in the fixture server's MCP `_meta` (checked against an exported trace in `tests/test_tracing.py`).
  - Replays, the tests and CI send nothing to Langfuse.
- **OpenAI Embeddings API** (`text-embedding-3-small`, third-party service): used by a live run (`--live`) and by `scripts/record-embeddings`.
  - A live run sends every fixture tool description once when the search index is built, and, for each `search_tools` call that reaches the embedding step, its query and, when one is given, its translation, in one batch.
  - The recording step sent the 41 texts listed in [fixtures/embeddings.json](fixtures/embeddings.json) once (2026-11-20; an earlier recording on 2026-11-19 sent 24 of them); the vectors in that file are OpenAI's output, rounded to float32.
  - Replays, the tests and CI send nothing to OpenAI; they use that file. Two of its vectors are also in [demo/query-vectors.json](demo/query-vectors.json), decoded to numbers, for the hybrid search query on the committed store.
- **Relate CLI usage metrics** (third-party service, part of the Relate CLI above): the CLI collects what it calls anonymous usage metrics by default (`relate telemetry status` in a fresh `HOME`: `enabled (default)`).
  - **Events and delivery.** The events carry a `distinct_id`, and the CLI keeps an `install_id` in `~/.config/relate/state.json`; its binary names the endpoint `https://api.mixpanel.com/track`, and it spools events under `~/.config/relate/` (`telemetry-*.jsonl`). The event names and keys seen in one replay are listed in [issue #4](https://github.com/pandas-studio/relate-preflight-agent/issues/4); none held query text or a path. Whether events are delivered was not measured.
  - **What this repository does.** The demo, the scripts and the tests launch Relate through `os_env`, which adds `DO_NOT_TRACK=1` (`preflight/paths.py`, `CHILD_ENV`), or through `scripts/relate`, which sets it; only the probe that measured it (`spikes/probe_telemetry.py`) and one control case in `tests/test_relate_telemetry.py` run the CLI without it, offline.
  - **What was measured.** On macOS arm64, with outbound connections denied except to loopback and Unix sockets, one replay with `DO_NOT_TRACK=1` left no file in its fresh `HOME`, where the issue's replay had left 50; the other cases measured are in [the result](spikes/results/relate-telemetry.txt).
  - **CI.** CI runs every step that starts Relate in a network namespace with only loopback up: through `scripts/no-network`, except the `install-measure` job's replay, which `spikes/measure_install.sh` runs under its own `unshare --net`. The steps that install, and the conformance job's fetch of toolgraph, start no Relate process and keep the network. CI also fails a job that leaves a `telemetry-*` file in the runner's `HOME` (`spikes/check_telemetry_left.py`).
  - **When you run the binary yourself,** Relate's own settings apply (`relate telemetry off`, or `DO_NOT_TRACK=1`).
- **Kiwi** ([kiwipiepy](https://github.com/bab2min/kiwipiepy) 0.24.1 and kiwipiepy-model 0.24.0, Apache-2.0, by bab2min): Korean morpheme analysis for the full-text source, run locally; the model files are checked against a SHA-256 manifest (`preflight/tokens.py`). Its models were trained by its author on corpora of the National Institute of Korean Language (its NOTICE); this repository redistributes no Kiwi file.

### AI use

- **In the demo:** a live run (`--live`) uses Claude (`claude-opus-5-5`) through the Anthropic API as the agent's model, and OpenAI `text-embedding-3-small` for search. A replay uses neither: its model turns are written by hand (`source: scripted`) and its embeddings come from the committed recording. What the model did in two live runs is committed as printed ([English request](spikes/results/live-cleanup.txt), with one path prefix replaced; [Korean request](spikes/results/live-ko-search.txt)).
- **The entrant** set the scope and the design decisions, approved each plan, and reviewed and approved each commit.
- **Claude Code** (Anthropic's coding agent, running Claude models) wrote the code, tests and documentation under the entrant's direction, apart from the Codex work named below. Commits made with Claude Code carry a `Co-Authored-By: Claude …` trailer; every commit in the history has one, including the ones that add Codex's work, which Claude Code committed. After Codex implemented the impact preview and the first version of the call-to-resource audit links (below), Claude Code revised that work in response to Codex's reviews of it: it replaced how a call's target resources are checked (the gate now records the arguments it validated, and the RCA load checks that record against the call and the store instead of validating the arguments again), scoped the RCA load's step lookups and its evidence pass to their own run, and split the work into commits.
- **OpenAI's Codex CLI** reviewed plans and commits, usually over several rounds. A second reviewer model reviewed two plans and a lock-based draft of the RCA build that was never committed, then debated that lock with Codex; both recommended removing it, and the entrant adopted that recommendation. [docs/devlog.md](docs/devlog.md) records what the reviews of the earlier work found and what changed because of them. Codex also implemented the impact preview (`demo/preview.py`, `demo/preview.html`, `scripts/preview`, their test) and the first version of the audit links, and assembled the English-captioned demo video from browser captures, actual replay output, read-only audit queries and the previously recorded Claude transcript.
