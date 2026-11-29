"""One refused call as a picture, drawn from a run's root-cause-analysis store.

    .venv/bin/python -I -m demo.diagram <rca store> <thread> <call id>

prints a mermaid flowchart of one policy refusal (a call with ``BLOCKED_BY`` evidence that
the gate resolved to a tool), for example ``demo-run/rca cleanup call-c4``: the walk along
``CAUSED_BY`` from the call's step back to the nearest request, what search and toolgraph
said about the tool in between, the call and its evidence, and the tool with the resources
and the policy the evidence points at. Every row of ``EDGES``, a single read-only
statement, becomes one edge line, and nothing is drawn that the store does not hold. A solid line
is a relationship the RCA load added (``preflight.rca.RELATIONSHIPS``), a dashed one was
in the store before it.

A label is made only of characters measured to come out as themselves, and a text with
anything else is refused, not escaped: mermaid 11.4.1 reads a quoted label as markdown,
its ``#NN;`` entities do not survive that (a backtick written as one still made a code
span), and it rewrites two things an allowed text could still spell, a link and an icon
(``_drawable``). A row is drawn only when it has the shape the statement returns from a
store ``preflight.rca`` built: text where text is expected, one known label on a node.

The picture is the same text for the same graph: rows are sorted by what they draw, and
two nodes that would be drawn alike are refused, since their order would then depend on
the order the rows came in.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from preflight.rca import RELATIONSHIPS, RcaError, _query

#: The edges of one policy refusal, one row each. ``back`` is every shortest walk to a
#: request (a checkpoint can add more than one); ``said`` covers the steps strictly between
#: the refusal and that request, as the ``requests`` query of ``preflight.rca`` does;
#: ``declared`` leads from what the tool declares down ``CONTAINS`` to the evidence's
#: resource. Its ``WHERE at IS NOT NULL`` is needed: for an evidence without a resource
#: Relate 1.1.0 would bind ``r`` anew and return every resource below the declared one.
EDGES = (
    "MATCH (:Run {thread_id: $thread})<-[:IN_RUN]-(s:Step)-[:MADE]->"
    "(c:Call {tool_call_id: $call})-[:OF]->(t:Tool) "
    "MATCH far = (s)-[:CAUSED_BY*1..32]->(:Step)-[:ASKED]->(:Task) "
    "WITH s, c, t, min(length(far)) AS hops "
    "MATCH back = (s)-[:CAUSED_BY*1..32]->(:Step)-[:ASKED]->(:Task) WHERE length(back) = hops "
    "MATCH made = (s)-[:MADE]->(c)-[:OF]->(t) "
    "MATCH blocked = (c)-[:BLOCKED_BY]->(x:Evidence)-[:UNDER]->(p:Policy) "
    "OPTIONAL MATCH at = (x)-[:AT]->(r:Resource)-[:GOVERNED_BY]->(p) "
    "OPTIONAL MATCH declared = (t)-[:READS|WRITES]->(:Resource)-[:CONTAINS*0..16]->(r) "
    "WHERE at IS NOT NULL "
    "OPTIONAL MATCH target = (c)-[:TARGETS]->(:Resource) "
    "OPTIONAL MATCH said = (s)-[:CAUSED_BY*1..32]->(:Step)-[:SUGGESTED|JUDGED]->(t) "
    "WHERE length(said) < hops "
    "WITH collect(back) AS p0, collect(made) AS p1, collect(blocked) AS p2, collect(at) AS p3, "
    "collect(declared) AS p4, collect(said) AS p5, collect(target) AS p6 "
    "UNWIND p0 + p1 + p2 + p3 + p4 + p5 + p6 AS path "
    "UNWIND relationships(path) AS e "
    "WITH DISTINCT e "
    "RETURN elementId(startNode(e)) AS src, labels(startNode(e)) AS src_labels, "
    "properties(startNode(e)) AS src_props, type(e) AS rel, properties(e) AS rel_props, "
    "elementId(endNode(e)) AS dst, labels(endNode(e)) AS dst_labels, "
    "properties(endNode(e)) AS dst_props"
)

#: Punctuation that comes out of a quoted mermaid label as itself (measured, mermaid 11.4.1).
PLAIN = frozenset(" .-:/,()?!'")
#: What marked, mermaid's markdown reader, turns into a link wherever it stands.
_LINK = re.compile(r"(?:https?|ftp)://|www\.", re.IGNORECASE)
#: What mermaid 11.4.1 turns into an icon (rendering-util/createText.ts, replaceIconSubstring).
_ICON = re.compile(r"fa[bklrs]?:fa-[\w-]", re.ASCII)  # JavaScript's \w is ASCII
#: The labels this picture has a node for. A node is drawn by the one of them it carries.
KINDS = ("Step", "Task", "Call", "Tool", "Evidence", "Resource", "Policy")


def _drawable(text: str) -> str:
    """``text`` if a label can hold it as it is; anything else is refused.

    Allowed: letters and digits of any script, single spaces inside the text, ``PLAIN``,
    and an underscore with a letter or digit on both sides (``DENY_DESCENDANT``; at a
    word's edge it is emphasis). A space at either end or two in a row are refused because
    a browser shows them as none or one: two texts would then be drawn alike.
    """
    for i, ch in enumerate(text):
        inside = 0 < i < len(text) - 1 and text[i - 1].isalnum() and text[i + 1].isalnum()
        if not (ch.isalnum() or ch in PLAIN or (ch == "_" and inside)):
            raise RcaError(f"cannot be drawn: a label would hold U+{ord(ch):04X}")
    if text != text.strip(" ") or "  " in text:
        raise RcaError("cannot be drawn: a label would hold a space a browser does not show")
    if _LINK.search(text) or _ICON.search(text):
        raise RcaError("cannot be drawn: mermaid would read a label as a link or an icon")
    return text


def _value(p: dict, key: str, kind: type = str, optional: bool = False):
    """``p[key]`` when it is exactly a ``kind``; ``None`` for an ``optional`` one not set."""
    value = p.get(key)
    if value is None and optional:
        return None
    if type(value) is not kind:
        raise RcaError(f"cannot be drawn: {key!r} of a row is not {kind.__name__}")
    return value


def _node(labels: list, p: dict) -> str:
    """One line for a node: a fixed word first, then the values the store holds for it."""
    kinds = [kind for kind in KINDS if kind in labels]
    if len(kinds) != 1:
        raise RcaError("cannot be drawn: a node that is not exactly one of " + ", ".join(KINDS))
    [kind] = kinds
    if kind == "Step":
        seq, name = _value(p, "seq", int), _value(p, "name", optional=True)
        parts = [f"step {seq}", name, _value(p, "error_msg", optional=True)]
    elif kind == "Task":
        parts = ["Task", _value(p, "text")]
    elif kind == "Call":
        parts = ["Call", _value(p, "tool_call_id"), _value(p, "name"), _value(p, "code")]
    elif kind == "Tool":
        parts = ["Tool", _value(p, "key")]
    elif kind == "Evidence":
        parts = ["Evidence", _value(p, "at", optional=True), _value(p, "policy")]
    elif kind == "Resource":
        parts = ["Resource", _value(p, "uri")]
    else:
        parts = ["Policy", _value(p, "id"), _value(p, "effect")]
    return _drawable(" ".join(part for part in parts if part is not None))


def _edge(rel: str, p: dict) -> str:
    if rel == "SUGGESTED":
        return _drawable(f"SUGGESTED rank {_value(p, 'rank', int)}")
    if rel == "JUDGED":
        if _value(p, "eligible", bool):
            return "JUDGED eligible"
        return _drawable(f"JUDGED {_value(p, 'reason')}")
    return _drawable(rel)


def _checked(r: object) -> dict:
    """``r`` if it has the columns of ``EDGES`` with their kinds of value."""
    kinds = {"src": str, "dst": str, "rel": str, "src_labels": list, "dst_labels": list}
    kinds |= {"src_props": dict, "rel_props": dict, "dst_props": dict}
    if not isinstance(r, dict) or any(type(r.get(key)) is not kind for key, kind in kinds.items()):
        raise RcaError("cannot be drawn: a row is not one of this picture's statement")
    return r


def mermaid(rows: list[dict]) -> str:
    """The rows of ``EDGES`` as a mermaid flowchart, the same text in whatever order they come."""
    texts: dict[str, str] = {}
    edges = []
    for r in map(_checked, rows):
        a, b = _node(r["src_labels"], r["src_props"]), _node(r["dst_labels"], r["dst_props"])
        edges.append((a, _edge(r["rel"], r["rel_props"]), b, r["src"], r["dst"], r["rel"]))
        texts[r["src"]], texts[r["dst"]] = a, b
    if len(set(texts.values())) != len(texts):
        raise RcaError("cannot be drawn: two different nodes would be drawn with the same text")
    ids: dict[str, str] = {}
    lines = ["graph TD"]
    for a, label, b, src, dst, rel in sorted(edges):
        for key, text in ((src, a), (dst, b)):
            if key not in ids:
                ids[key] = f"n{len(ids)}"
                lines.append(f'  {ids[key]}["{text}"]')
        link = f'-- "{label}" -->' if rel in RELATIONSHIPS else f'-. "{label}" .->'
        lines.append(f"  {ids[src]} {link} {ids[dst]}")
    return "\n".join(lines)


def refusal_edges(rca: Path, thread: str, call: str) -> list[dict]:
    """The rows of ``EDGES`` for one call of one thread; only a policy refusal has any."""
    rows = _query(rca, EDGES, thread=thread, call=call)
    if not rows:
        raise RcaError(f"no policy refusal {call!r} in {thread!r} with a request before it")
    return rows


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3:
        print("usage: python -I -m demo.diagram <rca store> <thread> <call id>", file=sys.stderr)
        return 2
    try:
        text = mermaid(refusal_edges(Path(args[0]), args[1], args[2]))
    except RcaError as exc:
        print("diagram: " + " ".join(str(exc).splitlines()), file=sys.stderr)
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
