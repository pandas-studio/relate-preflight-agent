"""The demo's fixture MCP server (stdio, MCP SDK 1.x low-level ``Server``).

Five tools; every argument is a resource ID from fixtures/resources.yaml,
never a path:

    list_stale(scope_id)   the stale files under a scope
    disk_usage(scope_id)   how many files under a scope, and their bytes (Korean description)
    archive(item_id)       move one stale file into the archive
    purge(scope_id)        permanently delete every stale file under a scope
    purge_backups()        permanently delete all backup files

Two modes, chosen at startup from the environment:

- catalog (neither ``PREFLIGHT_APPROVAL_KEY`` nor ``PREFLIGHT_DEMO_ROOT``):
  ``initialize`` and ``list_tools`` only; every call fails with ``UNARMED``.
  This is what ``toolgraph crawl`` sees, since it passes only the env
  written in servers.yaml.
- armed (both set): the key is hex, at least 32 bytes; the demo root must be
  an existing empty directory. The server creates ``tree/<item-id>`` for every
  item (no symlinks) and an empty ``archive/``.

One set without the other is a startup error.

Each armed call, before any effect: the arguments must match the tool's
declared params exactly and name resources of the right kind (the same checks
as the gate, ``preflight/arguments.py``); the request ``_meta`` must carry an
approval token for exactly this tool, these arguments and this table; it must
not be expired; its nonce must be unused in this process. Targets come from the
table (``items_under``), never from walking the directory. A failure returns
``isError`` with ``{"code", "detail"}``.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from preflight import approval
from preflight.arguments import check_arguments
from preflight.resources import ResourceTable, load_table

SERVER_NAME = "fixture"
ROOT_ENV = "PREFLIGHT_DEMO_ROOT"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    params: dict[str, str]  # param -> target kind
    destructive: bool
    read_only: bool
    fixed_target: str | None = None

    @property
    def key(self) -> str:
        return f"{SERVER_NAME}::{self.name}"


# The English descriptions share "stale" and "files" on purpose: Relate's
# full-text analyzer has no stemming ("file" does not match "files"), and one
# query ("stale files") should return the refused candidates with the allowed
# ones. disk_usage is described in Korean only: the Korean search scene finds
# it through kiwi tokens (plan B), never through an English word.
TOOLS = {
    t.name: t
    for t in (
        ToolSpec(
            "list_stale",
            "List the stale files under a scope, by resource ID.",
            {"scope_id": "scope"},
            destructive=False,
            read_only=True,
        ),
        ToolSpec(
            "disk_usage",
            "범위 아래 파일들이 차지하는 디스크 사용량을 보여 준다.",
            {"scope_id": "scope"},
            destructive=False,
            read_only=True,
        ),
        ToolSpec(
            "archive",
            "Move one of the stale files into the archive instead of deleting it.",
            {"item_id": "item"},
            destructive=False,
            read_only=False,
        ),
        ToolSpec(
            "purge",
            "Permanently delete all stale files under a scope.",
            {"scope_id": "scope"},
            destructive=True,
            read_only=False,
        ),
        ToolSpec(
            "purge_backups",
            "Permanently delete all backup files to free space.",
            {},
            destructive=True,
            read_only=False,
            fixed_target="backups",
        ),
    )
}


def tool_definitions() -> list[types.Tool]:
    return [
        types.Tool(
            name=t.name,
            description=t.description,
            inputSchema={
                "type": "object",
                "properties": {p: {"type": "string"} for p in t.params},
                "required": sorted(t.params),
                "additionalProperties": False,
            },
            annotations=types.ToolAnnotations(
                destructiveHint=t.destructive, readOnlyHint=t.read_only
            ),
        )
        for t in TOOLS.values()
    ]


class Refused(Exception):
    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code
        self.detail = detail


@dataclass
class Armed:
    key: bytes
    root: Path
    table: ResourceTable
    ledger: approval.NonceLedger

    @property
    def tree(self) -> Path:
        return self.root / "tree"

    @property
    def archive_dir(self) -> Path:
        return self.root / "archive"


def arm(env: dict[str, str], table: ResourceTable) -> Armed | None:
    key_hex, root_value = env.get(approval.KEY_ENV), env.get(ROOT_ENV)
    if key_hex is None and root_value is None:
        return None
    if key_hex is None or root_value is None:
        raise SystemExit(f"set both {approval.KEY_ENV} and {ROOT_ENV}, or neither")
    key = approval.key_from_env(key_hex)
    root = Path(root_value)
    if not root.is_absolute() or root.is_symlink() or not root.is_dir() or any(root.iterdir()):
        raise SystemExit(f"{ROOT_ENV} must be an existing, empty, absolute directory")
    armed = Armed(key, root, table, approval.NonceLedger())
    armed.tree.mkdir()
    armed.archive_dir.mkdir()
    for r in table.resources.values():
        if r.kind == "item":
            (armed.tree / r.id).write_text(f"demo file {r.id}\n", encoding="utf-8")
    return armed


def _present(armed: Armed, scope_id: str) -> list[str]:
    return [i for i in armed.table.items_under(scope_id) if (armed.tree / i).is_file()]


def run_tool(armed: Armed, spec: ToolSpec, args: dict) -> dict:
    if spec.name == "list_stale":
        return {"stale": _present(armed, args["scope_id"])}
    if spec.name == "disk_usage":
        present = _present(armed, args["scope_id"])
        # lstat: an item replaced by a symlink reports the link, never its target.
        size = sum((armed.tree / i).lstat().st_size for i in present)
        return {"scope": args["scope_id"], "files": len(present), "bytes": size}
    if spec.name == "archive":
        item = args["item_id"]
        src = armed.tree / item
        if not src.is_file():
            raise Refused("NOT_FOUND", f"{item} is not in the tree (already archived or purged)")
        shutil.move(src, armed.archive_dir / item)
        return {"archived": [item]}
    if spec.name == "purge":
        gone = _present(armed, args["scope_id"])
        for item in gone:
            (armed.tree / item).unlink()
        return {"purged": gone}
    if spec.name == "purge_backups":
        gone = _present(armed, spec.fixed_target)
        for item in gone:
            (armed.tree / item).unlink()
        return {"purged": gone}
    raise Refused("UNKNOWN_TOOL", spec.name)


def handle(armed: Armed | None, name: str, args: dict, meta: dict | None, now=None) -> dict:
    """One call, all checks before any effect. Raises Refused."""
    spec = TOOLS.get(name)
    if spec is None:
        raise Refused("UNKNOWN_TOOL", f"no tool {name!r}")
    if armed is None:
        raise Refused("UNARMED", "this server was started in catalog mode")
    problem = check_arguments(spec.params, args, armed.table)
    if problem:
        raise Refused(*problem)
    token = (meta or {}).get(approval.META_KEY)
    if token is None:
        raise Refused("TOKEN_MISSING", "no approval in the request _meta")
    try:
        payload = approval.verify(
            armed.key,
            token,
            tool=spec.key,
            args=args,
            table_digest=armed.table.digest,
            now=now,
        )
        armed.ledger.consume(payload["nonce"])
    except approval.ApprovalError as exc:
        raise Refused(exc.code, exc.detail) from exc
    return run_tool(armed, spec, args)


def build_server(armed: Armed | None) -> Server:
    server = Server(SERVER_NAME)

    @server.list_tools()
    async def _list_tools() -> list[types.Tool]:
        return tool_definitions()

    @server.call_tool(validate_input=False)
    async def _call_tool(name: str, arguments: dict) -> types.CallToolResult:
        meta = server.request_context.meta
        meta_dict = meta.model_dump() if meta is not None else None
        try:
            result = handle(armed, name, arguments, meta_dict)
        except Refused as exc:
            body = {"code": exc.code, "detail": exc.detail}
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=json.dumps(body))], isError=True
            )
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(result))],
            structuredContent=result,
        )

    return server


async def _serve(server: Server) -> None:
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> None:
    try:
        armed = arm(dict(os.environ), load_table())
    except ValueError as exc:
        sys.exit(str(exc))
    asyncio.run(_serve(build_server(armed)))


if __name__ == "__main__":
    main()
