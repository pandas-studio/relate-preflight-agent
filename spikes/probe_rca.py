"""Probe: can a replay's checkpoints become a causal graph in Relate, linked to the policy graph?

Runs two replays into fresh work directories, ingests every thread with
tracegraph (agent-tracegraph 0.10.0, through ``uvx``, network for the first
download only), and measures (the RCA entries of docs/devlog.md):

1. error steps tracegraph sees per thread (the error channel, commit 02930d3);
2. attribution: tracegraph's step ids are the checkpoint ids; each checkpoint's
   messages and gate_log extend its parent's exactly (prefix), and every row
   belongs to exactly one step (no missing, duplicate or unattributed rows);
3. evidence: a TOOL_NOT_ELIGIBLE path equals the one re-rendered from the store,
   a DENY_* {at, policy} is a GOVERNED_BY edge in the store, and the mutations
   (changed policy id, empty evidence, missing resource, unrelated pair) fail;
4. a clone of the run's store with the trace loaded (``relate query
   --fetch-params``, no server), and the RCA queries with their timings;
5. which values differ between the two replays.

    .venv/bin/python -I spikes/probe_rca.py > spikes/results/rca.txt

Output names no local path.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import messages_to_dict  # noqa: E402
from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: E402

from demo.replay import same  # noqa: E402
from preflight.paths import RELATE_BIN, REPO, os_env  # noqa: E402

TRACEGRAPH = ["uvx", "-q", "--from", "agent-tracegraph==0.10.0", "tracegraph"]
THREADS = ("multi-call", "malformed", "ko-search", "cleanup")
DEPTH = "32"


QUERIES = {
    "a: every call the gate did not allow, with what blocked it": (
        "MATCH (run:Run)<-[:IN_RUN]-(s:Step)-[:MADE]->(c:Call) WHERE c.code <> 'ALLOW' "
        "OPTIONAL MATCH (c)-[:OF]->(t:Tool) OPTIONAL MATCH (c)-[:BLOCKED_BY]->(p:Policy) "
        "OPTIONAL MATCH (c)-[:BLOCKED_AT]->(r:Resource) "
        "RETURN run.thread_id AS thread, s.seq AS step, c.code AS code, t.key AS tool, "
        "r.uri AS at, p.id AS policy ORDER BY thread, step, c.tool_call_id"
    ),
    "b: for each policy refusal, the request it served and where search ranked the tool": (
        "MATCH (run:Run)<-[:IN_RUN]-(s:Step)-[:MADE]->(c:Call)-[:BLOCKED_BY]->(p:Policy), "
        "(c)-[:OF]->(t:Tool) "
        "MATCH path = (s)-[:CAUSED_BY*1..32]->(a:Step)-[:ASKED]->(task:Task) "
        "WITH run, s, c, t, p, task, length(path) AS d ORDER BY d "
        "WITH run, s, c, t, p, collect(task)[0] AS task, min(d) AS hops "
        "OPTIONAL MATCH q = (s)-[:CAUSED_BY*1..32]->(g:Step)-[sg:SUGGESTED]->(t) "
        "WHERE length(q) < hops "
        "RETURN run.thread_id AS thread, s.seq AS step, task.text AS request, t.key AS tool, "
        "min(sg.rank) AS search_rank, p.id AS policy ORDER BY thread, step"
    ),
    "c: refusals per policy, across threads": (
        "MATCH (run:Run)<-[:IN_RUN]-(:Step)-[:MADE]->(c:Call)-[:BLOCKED_BY]->(p:Policy) "
        "RETURN p.id AS policy, count(c) AS refusals, "
        "collect(DISTINCT run.thread_id) AS threads ORDER BY policy"
    ),
}


EXPECTED_ERRORS = {"multi-call": 1, "malformed": 2, "ko-search": 2, "cleanup": 1}


def decoded(value):
    """A string holding a JSON object or array, parsed; anything else unchanged."""
    if isinstance(value, str) and value[:1] in "{[":
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def differing(a, b, path: str = "") -> list[str]:
    """Paths where two JSON-like values differ, compared with demo.replay.same (type-aware:
    0, false and null differ). A key present on one side only is reported as such, whatever
    its value. Strings that hold JSON are compared as the JSON they hold; list items are
    reported as ``[]``."""
    a, b = decoded(a), decoded(b)
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            sub = f"{path}.{k}" if path else k
            if (k in a) != (k in b):
                out.append(f"{sub} (only in one run)")
            else:
                out += differing(a[k], b[k], sub)
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [p for x, y in zip(a, b, strict=True) for p in differing(x, y, f"{path}[]")]
    return [] if same(a, b) else [path or "<root>"]


def by_seq(trace: dict) -> dict:
    """A trace with its step references (each step's ``step_id``, each edge's ``src`` and
    ``dst``) replaced by the step's seq, so two runs compare by position. No other field
    is touched."""
    seq = {s["step_id"]: f"step:{s['seq']}" for s in trace["steps"]}
    return {
        **trace,
        "steps": [{**s, "step_id": seq[s["step_id"]]} for s in trace["steps"]],
        "edges": [
            {**e, "src": seq.get(e["src"], e["src"]), "dst": seq.get(e["dst"], e["dst"])}
            for e in trace["edges"]
        ],
    }


def relate(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(RELATE_BIN), *args], capture_output=True, text=True, env=os_env(), check=False
    )


def ingest(db: Path, thread: str, dest: Path) -> dict:
    out = subprocess.run(
        [*TRACEGRAPH, "ingest", "--sqlite", str(db), "--thread", thread, "-o", str(dest)],
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip())
    return json.loads(dest.read_text())["trace"]


def history(db: Path, thread: str) -> list:
    with SqliteSaver.from_conn_string(str(db)) as saver:
        return list(reversed(list(saver.list({"configurable": {"thread_id": thread}}))))


def attribute(hist: list) -> dict:
    """Per checkpoint id: the messages and gate_log rows it added, against its own parent.

    Each checkpoint is compared with the checkpoint its ``parent_config`` names, not with
    the one listed before it, and the thread must be one chain (every parent is the
    previous checkpoint): a branch would make "what this step added" ambiguous.
    """
    added, problems, seen = {}, [], {}
    by_id = {t.config["configurable"]["checkpoint_id"]: t for t in hist}
    for i, t in enumerate(hist):
        cid = t.config["configurable"]["checkpoint_id"]
        parent_id = (t.parent_config or {}).get("configurable", {}).get("checkpoint_id")
        expected_parent = hist[i - 1].config["configurable"]["checkpoint_id"] if i else None
        if parent_id != expected_parent:
            problems.append(f"not one chain at {cid}: parent {parent_id}")
        parent = by_id.get(parent_id)
        before = parent.checkpoint["channel_values"] if parent else {}
        v = t.checkpoint["channel_values"]
        pm, pg = list(before.get("messages", [])), list(before.get("gate_log", []))
        m, g = list(v.get("messages", [])), list(v.get("gate_log", []))
        if [x.id for x in m[: len(pm)]] != [x.id for x in pm] or g[: len(pg)] != pg:
            problems.append(f"not a prefix of its parent at {cid}")
        new_g = g[len(pg) :]
        for r in new_g:
            if r["tool_call_id"] in seen:
                problems.append(f"duplicate {r['tool_call_id']}")
            seen[r["tool_call_id"]] = cid
        added[cid] = {"messages": m[len(pm) :], "gate_log": new_g, "error": v.get("error")}
    final = list(hist[-1].checkpoint["channel_values"].get("gate_log", [])) if hist else []
    if sorted(seen) != sorted(r["tool_call_id"] for r in final):
        problems.append(f"rows written {sorted(seen)} != final gate_log")
    return {"added": added, "problems": problems, "rows": seen}


def query(store: Path, statement: str, **params: str) -> list[dict]:
    args = ["query", "--database", str(store), "--read-only", "--jsonl"]
    for name, value in params.items():
        args += ["--param", f"{name}={json.dumps(value)}"]  # a JSON string stays a string
    out = relate(*args, statement)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip())
    return [json.loads(line) for line in out.stdout.splitlines() if line.strip()]


def render_paths(store: Path, key: str) -> dict[str, tuple[str, str]]:
    """toolgraph 0.4.1's DENY path strings for one tool, re-rendered from the store,
    each with the resource and policy it names."""
    found = query(
        store,
        "MATCH (t:Tool {key: $key})-[e:READS|WRITES]->(r:Resource)-[:GOVERNED_BY]->"
        "(p:Policy {effect: 'DENY'}) RETURN t.name AS t, type(e) AS e, r.uri AS r, p.id AS p",
        key=key,
    )
    return {
        f"({x['t']}) -{x['e']}-> ({x['r']}) -GOVERNED_BY-> ({x['p']}:DENY)": (x["r"], x["p"])
        for x in found
    }


def link(store: Path, row: dict) -> tuple[str, list]:
    """The policy-graph links for one gate_log row, or an error string."""
    code, ev = row["code"], row["evidence"]
    if code == "TOOL_NOT_ELIGIBLE":
        if not ev:
            return "error: no evidence", []
        paths = render_paths(store, row["tool"])
        missing = [e.get("path") for e in ev if e.get("path") not in paths]
        if missing:
            return "error: path not in store " + json.dumps(missing), []
        return "ok", [paths[e["path"]] for e in ev]
    if code in ("DENY_DESCENDANT", "DENY_ANCESTOR"):
        if not ev:
            return "error: no evidence", []
        for e in ev:
            hit = query(
                store,
                "MATCH (r:Resource {uri: $at})-[:GOVERNED_BY]->"
                "(p:Policy {id: $policy, effect: 'DENY'}) "
                "RETURN count(*) AS n",
                at=str(e.get("at")),
                policy=str(e.get("policy")),
            )
            if hit[0]["n"] != 1:
                return f"error: no GOVERNED_BY {e}", []
        return "ok", [(e["at"], e["policy"]) for e in ev]
    return "ok (no evidence to link)", []


def tool_json(message) -> dict | None:
    """A ToolMessage's JSON body (a string, or LangChain's list of text blocks)."""
    content = message.content
    if isinstance(content, list):
        content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
    try:
        return json.loads(content)
    except (TypeError, ValueError):
        return None


def load_document(trace: dict, attr: dict, store: Path) -> dict:
    """The rows to write for one thread: steps, causal edges, calls, tasks, suggestions."""
    doc = {
        "run": trace["trace"]["thread_id"],
        "steps": [],
        "edges": [],
        "calls": [],
        "tasks": [],
        "suggested": [],
        "judged": [],
    }
    for s in trace["steps"]:
        doc["steps"].append({k: s[k] for k in ("step_id", "seq", "name", "status", "error_msg")})
        added = attr["added"][s["step_id"]]
        for m in added["messages"]:
            kind = type(m).__name__
            if kind == "HumanMessage":
                doc["tasks"].append(
                    {"step_id": s["step_id"], "message_id": m.id, "text": m.content}
                )
            elif kind == "ToolMessage" and m.name == "search_tools":
                body = tool_json(m) or {}
                for rank, r in enumerate(body.get("results", []), 1):
                    doc["suggested"].append(
                        {
                            "step_id": s["step_id"],
                            "key": r["key"],
                            "rank": rank,
                            "score": r["score"],
                        }
                    )
            elif kind == "ToolMessage" and m.name == "eligible_tools":
                body = tool_json(m) or {}
                for key in body.get("eligible", []):
                    doc["judged"].append(
                        {"step_id": s["step_id"], "key": key, "eligible": True, "reason": None}
                    )
                for r in body.get("rejected", []):
                    doc["judged"].append(
                        {
                            "step_id": s["step_id"],
                            "key": r.get("tool_key") or r.get("candidate"),
                            "eligible": False,
                            "reason": r.get("reason"),
                        }
                    )
        for r in added["gate_log"]:
            verdict, links = link(store, r)
            if verdict.startswith("error"):
                raise RuntimeError(f"{r['tool_call_id']}: {verdict}")
            doc["calls"].append(
                {
                    "step_id": s["step_id"],
                    "tool_call_id": r["tool_call_id"],
                    "tool": r["tool"],
                    "code": r["code"],
                    "executed": r["executed"],
                    "blocks": [{"at": a, "policy": p} for a, p in links],
                }
            )
    for e in trace["edges"]:
        if e["type"] == "CAUSED_BY":
            doc["edges"].append({"src": e["src"], "dst": e["dst"], "origin": e["origin"]})
    return doc


LOAD = """
CREATE (run:Run {thread_id: $doc.run})
WITH run
UNWIND $doc.steps AS s
CREATE (:Step {step_id: s.step_id, seq: s.seq, name: s.name, status: s.status,
               error_msg: s.error_msg})-[:IN_RUN]->(run)
WITH count(*) AS steps
UNWIND $doc.edges AS e
MATCH (a:Step {step_id: e.src}), (b:Step {step_id: e.dst})
CREATE (a)-[:CAUSED_BY {origin: e.origin}]->(b)
WITH count(*) AS edges
UNWIND $doc.tasks AS t
MATCH (s:Step {step_id: t.step_id})
CREATE (s)-[:ASKED]->(:Task {message_id: t.message_id, text: t.text})
WITH count(*) AS tasks
UNWIND $doc.suggested AS g
MATCH (s:Step {step_id: g.step_id}), (tool:Tool {key: g.key})
CREATE (s)-[:SUGGESTED {rank: g.rank, score: g.score}]->(tool)
WITH count(*) AS suggested
UNWIND $doc.judged AS j
MATCH (s:Step {step_id: j.step_id}), (tool:Tool {key: j.key})
CREATE (s)-[:JUDGED {eligible: j.eligible, reason: j.reason}]->(tool)
WITH count(*) AS judged
UNWIND $doc.calls AS c
MATCH (s:Step {step_id: c.step_id})
CREATE (s)-[:MADE]->(call:Call {tool_call_id: c.tool_call_id, code: c.code, executed: c.executed})
WITH call, c
OPTIONAL MATCH (tool:Tool {key: c.tool})
FOREACH (_ IN CASE WHEN tool IS NULL THEN [] ELSE [1] END | CREATE (call)-[:OF]->(tool))
WITH call, c
UNWIND (CASE WHEN size(c.blocks) = 0 THEN [null] ELSE c.blocks END) AS b
OPTIONAL MATCH (r:Resource {uri: b.at})-[:GOVERNED_BY]->(p:Policy {id: b.policy})
FOREACH (_ IN CASE WHEN p IS NULL THEN [] ELSE [1] END |
  CREATE (call)-[:BLOCKED_AT]->(r), (call)-[:BLOCKED_BY]->(p))
RETURN count(DISTINCT call) AS calls
"""


FAILURES: list[str] = []


def require(label: str, ok: bool) -> None:
    """Print a requirement's outcome; a failed one makes the probe exit 1."""
    print(f"  [{'ok' if ok else 'FAIL'}] {label}")
    if not ok:
        FAILURES.append(label)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        runs = {}
        for name in ("run1", "run2"):
            out = subprocess.run(
                [str(REPO / "scripts" / "replay"), "--workdir", str(tmp / name)],
                capture_output=True,
                text=True,
                check=False,
            )
            print(
                f"[{'ok' if out.returncode == 0 else 'FAIL'}] replay into <{name}>: "
                f"exit {out.returncode}"
            )
            if out.returncode != 0:
                return 1
            runs[name] = tmp / name
        run = runs["run1"]
        db, store = run / "checkpoints.sqlite", run / "store"

        print("\n1. error steps tracegraph 0.10.0 sees (status == error), per thread")
        traces = {t: ingest(db, t, tmp / f"{t}.json") for t in THREADS}
        for t, tr in traces.items():
            errs = [
                (s["seq"], s["name"], s["error_msg"]) for s in tr["steps"] if s["status"] == "error"
            ]
            print(f"  {t}: {len(tr['steps'])} steps, {len(errs)} error: {errs}")
            require(f"{t}: {len(errs)} error steps", len(errs) == EXPECTED_ERRORS[t])

        print("\n2. attribution (step ids = checkpoint ids; prefix; rows per step)")
        attrs = {}
        for t in THREADS:
            hist = history(db, t)
            ids = [h.config["configurable"]["checkpoint_id"] for h in hist]
            same = sorted(ids) == sorted(s["step_id"] for s in traces[t]["steps"])
            a = attribute(hist)
            attrs[t] = a
            guarded = {
                s["seq"]: len(a["added"][s["step_id"]]["gate_log"])
                for s in traces[t]["steps"]
                if s["name"] == "guarded"
            }
            print(f"  {t}: gate_log rows per guarded step (seq: n): {guarded}")
            require(f"{t}: step ids == checkpoint ids", same)
            require(f"{t}: attribution problems {a['problems']}", not a["problems"])
            steps = {s["step_id"] for s in traces[t]["steps"]}
            require(f"{t}: every row's step is in the trace", set(a["rows"].values()) <= steps)
        if FAILURES:
            print("\nattribution failed: nothing is loaded")
            return 1

        print("\n3. evidence links against the run's store")
        for t in THREADS:
            for added in attrs[t]["added"].values():
                for r in added["gate_log"]:
                    if r["code"] != "ALLOW":
                        verdict, _ = link(store, r)
                        require(
                            f"{t} {r['tool_call_id']} {r['code']} {r['tool']}: {verdict}",
                            not verdict.startswith("error"),
                        )
        ko = [r for a in attrs["ko-search"]["added"].values() for r in a["gate_log"]]
        tne = next(r for r in ko if r["code"] == "TOOL_NOT_ELIGIBLE")
        dd = next(r for r in ko if r["code"] == "DENY_DESCENDANT")
        mutations = {
            "path with another policy id": {
                **tne,
                "evidence": [
                    {"path": tne["evidence"][0]["path"].replace("backups-deny", "protected-deny")}
                ],
            },
            "TOOL_NOT_ELIGIBLE with no evidence": {**tne, "evidence": []},
            "{at, policy} with a missing resource": {
                **dd,
                "evidence": [{"at": "demo://resource/nowhere", "policy": "protected-deny"}],
            },
            "{at, policy} both present, no GOVERNED_BY": {
                **dd,
                "evidence": [{"at": "demo://resource/data-protected", "policy": "backups-deny"}],
            },
        }
        for label, row in mutations.items():
            verdict = link(store, row)[0]
            require(f"mutation refused, {label}: {verdict}", verdict.startswith("error"))

        print(
            "\n4. a clone of the run's store with the traces loaded, and the RCA queries "
            "(prototype loader: it measures feasibility and timing; it does not check every "
            "reference or keep several evidence pairs apart, which preflight/rca.py must)"
        )
        rca = tmp / "rca"
        start = time.perf_counter()
        clone = relate("clone", str(store), str(rca))
        require(
            f"clone: exit {clone.returncode} in {time.perf_counter() - start:.2f} s",
            clone.returncode == 0,
        )
        for t in THREADS:
            doc = load_document(traces[t], attrs[t], store)
            path = tmp / f"load-{t}.json"
            path.write_text(json.dumps(doc))
            start = time.perf_counter()
            out = relate(
                "query", "--database", str(rca), "--jsonl", "--fetch-params", f"doc={path}", LOAD
            )
            require(
                f"load {t}: exit {out.returncode} in {time.perf_counter() - start:.2f} s "
                f"{out.stdout.strip() or out.stderr.strip()[:300]}",
                out.returncode == 0,
            )
        for label, statement in QUERIES.items():
            start = time.perf_counter()
            out = relate(
                "query",
                "--database",
                str(rca),
                "--read-only",
                "--jsonl",
                "--max-traversal-depth",
                DEPTH,
                statement,
            )
            require(
                f"({label}) exit {out.returncode} in {time.perf_counter() - start:.2f} s",
                out.returncode == 0,
            )
            for line in (out.stdout.strip() or out.stderr.strip()[:500]).splitlines():
                print("    " + line)

        print("\n5. values that differ between the two replays")
        other = {
            t: ingest(runs["run2"] / "checkpoints.sqlite", t, tmp / f"{t}-2.json") for t in THREADS
        }
        for t in THREADS:
            a, b = traces[t], other[t]
            fields = sorted(set(differing(by_seq(a), by_seq(b))))
            print(f"  {t}: trace fields that differ (step ids compared by seq): {fields}")
            ids_differ = {s["step_id"] for s in a["steps"]} != {s["step_id"] for s in b["steps"]}
            print(f"    step ids differ between the runs: {ids_differ}")
            h1, h2 = history(db, t), history(runs["run2"] / "checkpoints.sqlite", t)
            m1 = messages_to_dict(h1[-1].checkpoint["channel_values"]["messages"])
            m2 = messages_to_dict(h2[-1].checkpoint["channel_values"]["messages"])
            paths = sorted({p for x, y in zip(m1, m2, strict=True) for p in differing(x, y)})
            print(f"    message fields that differ: {paths}")
    if FAILURES:
        print(f"\nFAILED: {len(FAILURES)} requirement(s)")
        return 1
    print("\nall requirements met")
    return 0


if __name__ == "__main__":
    sys.exit(main())
