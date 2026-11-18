"""Resource containment in Relate: ``(:Resource)-[:CONTAINS]->(:Resource)`` from the table.

toolgraph 0.4.1 has no containment relation, so this module owns it. The
pipeline runs it right after ``toolgraph ingest-manifest``:

    reset -> init-schema -> crawl -> ingest-manifest -> write_containment

``write_containment`` runs in one write transaction and raises
``ContainmentError`` (rolling back) unless:

- every Resource that carries governance (``READS``/``WRITES`` in,
  ``GOVERNED_BY`` out) has a URI in the table — a DENY authored on a typo'd
  URI would otherwise sit outside the tree and never apply;
- toolgraph's ``GraphMeta.governance_digest`` exists (ingest wrote it).

It then replaces every ``CONTAINS`` edge with the table's, drops table-prefixed
Resources the table no longer lists once nothing references them, and leaves
exactly one ``(:ContainmentState {id:'demo'})`` holding the table digest and
the governance digest it saw.

``TARGET_STATEMENT`` is the gate's read: for one target it returns exactly one
row with ``fresh`` (one state node, its table digest equals the caller's, and
its governance digest equals the graph's current one — so a later re-ingest
of changed governance, a reset, or a table edit all read as not fresh),
``found``, every ``CONTAINS`` edge in the graph (any labels; an endpoint that
is not a ``Resource`` reads as a null URI, so a relabelled node breaks the
equality below instead of silently leaving the DENY reads), and the DENY
policies on the target or its ancestors and on its descendants within
``CONTAINMENT_DEPTH`` hops. ``interpret`` reports ``fresh=False`` unless the
target exists and the graph's edge set equals the table's exactly. With an
exact tree and a table no deeper than ``CONTAINMENT_DEPTH`` (enforced by the
loader), the bounded DENY reads see every ancestor and descendant, so an edge
added or removed behind the writer's back cannot hide a DENY. The demo table
has ten edges; reading all of them costs nothing.

What it cannot see: governance edited by direct Cypher instead of
``ingest-manifest`` (toolgraph's digest does not change), such as a removed
``GOVERNED_BY`` edge or a ``Policy`` relabelled or given another ``effect``. The demo run owns its
store, so nothing else writes to it (plan section 5b).
"""

from __future__ import annotations

from dataclasses import dataclass

from preflight.resources import CONTAINMENT_DEPTH, URI_PREFIX, ResourceTable

STATE_ID = "demo"


class ContainmentError(RuntimeError):
    pass


class ContainmentQueryError(RuntimeError):
    """The target read returned something other than the one-row contract."""


_GOVERNED_URIS = """
MATCH (r:Resource)
WHERE EXISTS { MATCH (r)<-[:READS|WRITES]-() } OR EXISTS { MATCH (r)-[:GOVERNED_BY]->() }
RETURN DISTINCT r.uri AS uri
"""

_GOVERNANCE_DIGEST = (
    "MATCH (m:GraphMeta {id:'singleton'}) RETURN m.governance_digest AS digest LIMIT 2"
)

_DROP_CONTAINS = "MATCH ()-[c:CONTAINS]->() DELETE c"

_WRITE_EDGES = """
UNWIND $edges AS e
MERGE (p:Resource {uri: e.parent})
MERGE (c:Resource {uri: e.child})
MERGE (p)-[:CONTAINS]->(c)
"""

_WRITE_NODES = "UNWIND $uris AS u MERGE (:Resource {uri: u})"

_PRUNE = """
MATCH (r:Resource)
WHERE r.uri STARTS WITH $prefix AND NOT r.uri IN $uris AND NOT EXISTS { MATCH (r)--() }
DELETE r
"""

_REPLACE_STATE = "MATCH (s:ContainmentState) DETACH DELETE s"

_WRITE_STATE = """
CREATE (s:ContainmentState {id: $id})
SET s.table_digest = $table_digest, s.governance_digest = $governance_digest
"""

_D = CONTAINMENT_DEPTH

TARGET_STATEMENT = f"""
OPTIONAL MATCH (x)-[:CONTAINS]->(y)
WITH collect(DISTINCT CASE WHEN x IS NULL THEN null ELSE [
       CASE WHEN x:Resource THEN x.uri ELSE null END,
       CASE WHEN y:Resource THEN y.uri ELSE null END] END) AS edges
OPTIONAL MATCH (s:ContainmentState)
WITH edges, collect(s) AS states
OPTIONAL MATCH (m:GraphMeta {{id:'singleton'}})
WITH edges, states, m
WITH edges, coalesce(
       size(states) = 1
       AND states[0].id = $state_id
       AND states[0].table_digest = $table_digest
       AND states[0].governance_digest = m.governance_digest,
       false) AS fresh
OPTIONAL MATCH (t:Resource {{uri: $uri}})
WITH edges, fresh, t
OPTIONAL MATCH (t)<-[:CONTAINS*0..{_D}]-(a:Resource)-[:GOVERNED_BY]->(p:Policy {{effect:'DENY'}})
WITH edges, fresh, t,
     collect(DISTINCT CASE WHEN p IS NULL THEN null ELSE {{at: a.uri, policy: p.id}} END) AS up
OPTIONAL MATCH (t)-[:CONTAINS*1..{_D}]->(d:Resource)-[:GOVERNED_BY]->(q:Policy {{effect:'DENY'}})
WITH edges, fresh, t, up,
     collect(DISTINCT CASE WHEN q IS NULL THEN null ELSE {{at: d.uri, policy: q.id}} END) AS down
RETURN fresh, t IS NOT NULL AS found, edges, up, down
LIMIT 2
"""


@dataclass(frozen=True)
class TargetFacts:
    """``ancestors``/``descendants`` are DENY evidence rows, sorted."""

    fresh: bool
    found: bool
    ancestors: tuple[dict, ...]
    descendants: tuple[dict, ...]


def _evidence(rows: object, column: str) -> tuple[dict, ...]:
    if not isinstance(rows, list):
        raise ContainmentQueryError(f"{column}: expected a list, got {type(rows).__name__}")
    out = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) != {"at", "policy"}
            or not isinstance(row["at"], str)
            or not isinstance(row["policy"], str)
        ):
            raise ContainmentQueryError(f"{column}: malformed evidence row {row!r}")
        out.append({"at": row["at"], "policy": row["policy"]})
    return tuple(sorted(out, key=lambda e: (e["at"], e["policy"])))


def _edges(value: object) -> frozenset[tuple]:
    """Edge pairs as returned; a null endpoint (a node without a URI) stays null
    and so can never equal a table edge."""
    if not isinstance(value, list):
        raise ContainmentQueryError("edges: expected a list")
    out = set()
    for pair in value:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ContainmentQueryError(f"edges: malformed pair {pair!r}")
        if not all(end is None or isinstance(end, str) for end in pair):
            raise ContainmentQueryError(f"edges: malformed pair {pair!r}")
        out.add((pair[0], pair[1]))
    return frozenset(out)


def interpret(records: list[dict], table: ResourceTable, resource_id: str) -> TargetFacts:
    """Check the one-row contract of TARGET_STATEMENT and normalize its row.

    ``fresh`` is the statement's answer AND the target exists AND the graph's
    ``CONTAINS`` edge set equals the table's.
    """
    if len(records) != 1:
        raise ContainmentQueryError(f"expected exactly one row, got {len(records)}")
    row = records[0]
    if set(row) != {"fresh", "found", "edges", "up", "down"}:
        raise ContainmentQueryError(f"unexpected columns {sorted(row)}")
    if not isinstance(row["fresh"], bool) or not isinstance(row["found"], bool):
        raise ContainmentQueryError("fresh and found must be booleans")
    tree_ok = _edges(row["edges"]) == frozenset(table.edges())
    return TargetFacts(
        fresh=row["fresh"] and row["found"] and tree_ok,
        found=row["found"],
        ancestors=_evidence(row["up"], "up"),
        descendants=_evidence(row["down"], "down"),
    )


def target_params(table: ResourceTable, resource_id: str) -> dict:
    return {
        "state_id": STATE_ID,
        "table_digest": table.digest,
        "uri": table.resources[resource_id].uri,
    }


def read_target(session, table: ResourceTable, resource_id: str) -> TargetFacts:
    """Synchronous TARGET_STATEMENT read (tests and probes; the gate runs it async)."""

    def work(tx):
        return [dict(r) for r in tx.run(TARGET_STATEMENT, target_params(table, resource_id))]

    return interpret(session.execute_read(work), table, resource_id)


def _write(tx, table: ResourceTable) -> dict:
    governed = sorted(r["uri"] for r in tx.run(_GOVERNED_URIS))
    outside = [u for u in governed if u not in table.uris]
    if outside:
        raise ContainmentError(f"governance names resources outside the table: {outside}")
    digests = [r["digest"] for r in tx.run(_GOVERNANCE_DIGEST)]
    if len(digests) != 1 or not isinstance(digests[0], str) or not digests[0]:
        raise ContainmentError(
            "no governance digest in the graph; run `scripts/tg ingest-manifest` first"
        )
    tx.run(_DROP_CONTAINS).consume()
    edges = [{"parent": p, "child": c} for p, c in table.edges()]
    tx.run(_WRITE_NODES, uris=sorted(table.uris)).consume()
    tx.run(_WRITE_EDGES, edges=edges).consume()
    tx.run(_PRUNE, prefix=URI_PREFIX, uris=sorted(table.uris)).consume()
    tx.run(_REPLACE_STATE).consume()
    tx.run(
        _WRITE_STATE,
        id=STATE_ID,
        table_digest=table.digest,
        governance_digest=digests[0],
    ).consume()
    return {
        "contains": len(edges),
        "table_digest": table.digest,
        "governance_digest": digests[0],
    }


def write_containment(session, table: ResourceTable) -> dict:
    """Replace the graph's containment with ``table``'s, in one write transaction."""
    return session.execute_write(_write, table)
