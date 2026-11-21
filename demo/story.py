"""A finished thread as lines a person can read, and a query's rows as a table.

Everything here is computed from what the run produced: the thread's messages, its
``gate_log`` and the demo root's manifest before and after. The replay file is not an
input, so a line cannot show what the script expected instead of what happened.

Every value passes through ``show``, which writes a character that is not printable
(a line break, an escape, U+2028) as its escape. A value therefore stays on its line,
and a story line never starts like one of the reporter's (``RESULT:``, ``[FAIL]``, ``[ok]``).
"""

from __future__ import annotations

import json
import unicodedata
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from demo.agent import UnanswerableTurn, route, turn_calls
from demo.replay import text_of

CALL = " " * 9
MORE = " " * 11


class StoryError(ValueError):
    """The messages and the gate log do not describe one run; nothing is printed for it."""


def show(value: Any) -> str:
    text = value if isinstance(value, str) else _json(value)
    return "".join(
        c if c.isprintable() else c.encode("unicode_escape").decode("ascii") for c in text
    )


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _short(key: Any) -> str:
    """A tool key without its server (``fixture::purge`` -> ``purge``)."""
    return show(key.rsplit("::", 1)[-1] if isinstance(key, str) else key)


def _body(reply: ToolMessage) -> Any:
    """The reply's JSON, or its text when it is not JSON."""
    text = text_of(reply.content)
    try:
        return json.loads(text)
    except ValueError:
        return text


def _label(call: dict) -> str:
    name, args = show(call.get("name")), call.get("args")
    if isinstance(args, dict) and not call.get("invalid"):
        return f"{name}({', '.join(f'{show(k)}={show(v)}' for k, v in args.items())})"
    return f"{name}(unparsed: {show(args)})"


def _result(result: Any) -> str:
    if not isinstance(result, dict):
        return show(result)
    parts = []
    for key in sorted(result):
        value = result[key]
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            value = ", ".join(value)
        parts.append(f"{show(key)}: {show(value)}")
    return " · ".join(parts)


def _evidence(row: Any) -> str:
    if isinstance(row, dict) and all(isinstance(v, str) for v in row.values()):
        if set(row) == {"path"}:
            return show(row["path"])
        if set(row) == {"at", "policy"}:
            return f"{show(row['at'])} -GOVERNED_BY-> {show(row['policy'])}"
    return show(row)


def _guarded(call: dict, reply: ToolMessage, row: dict) -> list[str]:
    """A call the gate answered: it ran, the gate refused it, or the server failed it."""
    body = _body(reply)
    if row["code"] == "ALLOW" and reply.status == "success":
        result = body.get("result") if isinstance(body, dict) else body
        return [f"{CALL}{_label(call)}  ran  {_result(result)}"]
    word = "FAILED" if row["executed"] else "REFUSED"
    lines = [f"{CALL}{_label(call)}  {word} {show(row['code'])}"]
    detail = body.get("detail") if isinstance(body, dict) else body
    if detail:
        lines.append(MORE + show(detail))
    lines.extend(MORE + _evidence(e) for e in row["evidence"])
    return lines


def _ranked(body: Any) -> str | None:
    results = body.get("results") if isinstance(body, dict) else None
    if not isinstance(results, list) or not all(
        isinstance(r, dict) and isinstance(r.get("key"), str) for r in results
    ):
        return None
    if not results:
        return None  # the whole answer is shown then: it says why nothing was found
    return "  ".join(f"{n} {_short(r['key'])}" for n, r in enumerate(results, 1))


def _eligibility(body: Any) -> list[str] | None:
    """toolgraph's answer: the eligible tools, then each rejected one with its DENY paths."""
    if not isinstance(body, dict):
        return None
    eligible, rejected = body.get("eligible"), body.get("rejected")
    if not isinstance(eligible, list) or not all(isinstance(k, str) for k in eligible):
        return None
    if not isinstance(rejected, list) or not all(isinstance(r, dict) for r in rejected):
        return None
    lines = ["eligible  " + (", ".join(_short(k) for k in eligible) or "(none)")]
    for row in rejected:
        # a candidate toolgraph matched to no tool is shown as it was sent, server and all
        key = row.get("tool_key")
        named = _short(key) if isinstance(key, str) else show(row.get("candidate"))
        lines.append(f"rejected  {named}  {show(row.get('reason'))}")
        paths = row.get("paths")
        lines.extend("  " + show(p) for p in (paths if isinstance(paths, list) else []))
    return lines


def _rows(body: Any) -> list[str] | None:
    """A query's answer: each row on a line, as it came. An answer with no row is followed
    by what the reader noted about the statement, which is where an empty result is
    explained; an answer that carries an error says so first."""
    rows = body.get("rows") if isinstance(body, dict) else None
    if not isinstance(rows, list):
        return None
    lines = []
    if body.get("error") is not None:
        lines.append("error  " + show(body["error"]))
    if rows:
        return lines + [show(row) for row in rows]
    notes = body.get("notifications")
    return [*lines, "(no rows)", *(show(n) for n in (notes if isinstance(notes, list) else []))]


def _read(call: dict, reply: ToolMessage) -> list[str]:
    """A read tool's call and reply: an error first, then what the two tools the agent
    chooses by say, and the rows a query read. The call is shown with its arguments, as a
    guarded one is: the search's translation and a query's statement are what the turn did."""
    label, body = _label(call), _body(reply)
    if reply.status != "success":
        if isinstance(body, dict) and "code" in body:
            said = f"{show(body['code'])}: {show(body.get('detail', ''))}"
        else:
            said = show(body)
        return [f"{CALL}{label}  error {said}"]
    said = None
    if call.get("name") == "search_tools" and (ranked := _ranked(body)) is not None:
        said = [ranked]
    elif call.get("name") == "eligible_tools":
        said = _eligibility(body)
    elif call.get("name") == "read_cypher":
        said = _rows(body)
    elif call.get("name") != "search_tools":
        return [f"{CALL}{label}  ok"]
    if said is None:
        return [f"{CALL}{label}  ok {show(body)}"]
    return [f"{CALL}{label}", *(MORE + line for line in said)]


def files_line(before: dict, after: dict) -> str:
    """The net change between two manifests of the demo root (``demo.replay.manifest``)."""
    if before == after:
        return "files  unchanged"
    old, new = before["files"], after["files"]
    gone = sorted(set(old) - set(new))
    made = sorted(set(new) - set(old))
    events = []
    for path in gone:
        # the one move the fixture makes: archive renames tree/<id> to archive/<id>,
        # and an id has no "/" in it
        name = path.removeprefix("tree/")
        moved = "archive/" + name
        is_item = path.startswith("tree/") and "/" not in name
        if is_item and moved in made and new[moved] == old[path]:
            made.remove(moved)
            events.append((path, f"{show(path)} → {show(moved)}"))
        else:
            events.append((path, f"{show(path)} removed"))
    events += [(path, f"{show(path)} created") for path in made]
    events += [(p, f"{show(p)} changed") for p in set(old) & set(new) if old[p] != new[p]]
    parts = [text for _, text in sorted(events)]
    dirs_old, dirs_new = set(before["dirs"]), set(after["dirs"])
    parts += [f"dir {show(d)} removed" for d in sorted(dirs_old - dirs_new)]
    parts += [f"dir {show(d)} created" for d in sorted(dirs_new - dirs_old)]
    same = sum(1 for p in set(old) & set(new) if old[p] == new[p])
    if same:
        parts.append(f"{same} unchanged")
    return "files  " + " · ".join(parts)


def thread_lines(
    thread_id: str,
    source: str,
    messages: list,
    gate_log: list[dict],
    before: dict,
    after: dict,
) -> list[str]:
    """One thread: what was asked, each turn's words and calls, each call's answer, the files.

    A call is matched with its reply inside its own turn (an id is unique only there),
    and a turn that went through the gate takes the next ``gate_log`` rows in call order.
    A gate row decides how a call reads even when the call names a read tool: the gate
    refuses every call of a turn that has more than one.
    """
    lines = [f"── {show(thread_id)} ── model turns: {show(source)} ──"]
    used = 0
    index = 0
    while index < len(messages):
        message = messages[index]
        index += 1
        if isinstance(message, HumanMessage):
            lines.append("user   " + show(text_of(message.content)))
            continue
        if not isinstance(message, AIMessage):
            raise StoryError(f"{type(message).__name__} where a request or a model turn belongs")
        if said := text_of(message.content):
            lines.append("agent  " + show(said))
        try:
            calls = turn_calls(message)
        except UnanswerableTurn as exc:
            raise StoryError(str(exc)) from exc
        if not calls:
            continue
        replies: dict[str, ToolMessage] = {}
        while index < len(messages) and isinstance(messages[index], ToolMessage):
            reply = messages[index]
            index += 1
            if reply.tool_call_id in replies:
                raise StoryError(f"two replies to {reply.tool_call_id!r} in one turn")
            replies[reply.tool_call_id] = reply
        ids = [c["id"] for c in calls]
        if set(replies) != set(ids):
            raise StoryError(f"calls {ids!r} were answered as {sorted(replies)!r}")
        if route({"messages": [message]}) != "guarded":
            lines.extend(_read(calls[0], replies[ids[0]]))
            continue
        rows = gate_log[used : used + len(calls)]
        used += len(calls)
        if [r.get("tool_call_id") for r in rows] != ids:
            got = [r.get("tool_call_id") for r in rows]
            raise StoryError(f"calls {ids!r} have the gate log rows {got!r}")
        for call, row in zip(calls, rows, strict=True):
            lines.extend(_guarded(call, replies[call["id"]], row))
    if used != len(gate_log):
        raise StoryError(f"{len(gate_log) - used} gate log rows belong to no call")
    lines.append(files_line(before, after))
    return lines


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def table(title: str, rows: list[dict], columns: tuple[str, ...] = ()) -> list[str]:
    """``rows`` under ``title``: ``columns`` first, in that order, then any other key a row has."""
    lines = [show(title)]
    if not rows:
        return [*lines, "  (no rows)"]
    present = {key for row in rows for key in row}
    header = [c for c in columns if c in present] + sorted(present - set(columns))
    cells = [[show(c) for c in header]]
    cells += [[show(row[c]) if c in row else "" for c in header] for row in rows]
    widths = [max(_width(line[i]) for line in cells) for i in range(len(header))]
    for line in cells:
        padded = (cell + " " * (w - _width(cell)) for cell, w in zip(line, widths, strict=True))
        lines.append(("  " + "  ".join(padded)).rstrip())
    return lines
