"""The fixture MCP server over real stdio (fixtures/server.py): modes, approval checks, effects."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from demo.replay import manifest
from fixtures import server
from preflight import approval
from preflight.pipeline import fixture_server_command
from preflight.resources import load_table

TABLE = load_table()
CMD = fixture_server_command()


def base_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith("PREFLIGHT_")}


def _flip(tok: str) -> str:
    return tok[:-1] + ("0" if tok[-1] != "0" else "1")


def body(res) -> dict:
    return json.loads(res.content[0].text)


async def with_session(env: dict, fn):
    params = StdioServerParameters(command=CMD[0], args=CMD[1:], env=env)
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        return await fn(session)


class Armed:
    def __init__(self, tmp_path):
        self.key = approval.new_key()
        self.root = tmp_path / "demo"
        self.root.mkdir()
        self.env = {
            **base_env(),
            approval.KEY_ENV: self.key.hex(),
            "PREFLIGHT_DEMO_ROOT": str(self.root),
        }

    def token(self, tool, args, **over):
        params = {
            "tool": f"fixture::{tool}",
            "args": args,
            "table_digest": TABLE.digest,
            "graph_generation": 1,
        }
        params.update(over)
        return approval.issue(self.key, **params)

    def run(self, fn):
        return asyncio.run(with_session(self.env, fn))

    def files(self):
        return (
            sorted(p.name for p in (self.root / "tree").iterdir()),
            sorted(p.name for p in (self.root / "archive").iterdir()),
        )


@pytest.fixture
def armed(tmp_path):
    return Armed(tmp_path)


def test_catalog_mode_lists_tools_and_refuses_calls():
    async def fn(s):
        tools = (await s.list_tools()).tools
        res = await s.call_tool("archive", {"item_id": "tmp-1"})
        return tools, res

    tools, res = asyncio.run(with_session(base_env(), fn))
    assert sorted(t.name for t in tools) == [
        "archive",
        "disk_usage",
        "list_stale",
        "purge",
        "purge_backups",
    ]
    schemas = {t.name: t.inputSchema for t in tools}
    assert schemas["archive"] == {
        "type": "object",
        "properties": {"item_id": {"type": "string"}},
        "required": ["item_id"],
        "additionalProperties": False,
    }
    assert schemas["disk_usage"] == {
        "type": "object",
        "properties": {"scope_id": {"type": "string"}},
        "required": ["scope_id"],
        "additionalProperties": False,
    }
    assert schemas["purge_backups"]["properties"] == {}
    hints = {t.name: (t.annotations.destructiveHint, t.annotations.readOnlyHint) for t in tools}
    assert hints == {
        "archive": (False, False),
        "disk_usage": (False, True),
        "list_stale": (False, True),
        "purge": (True, False),
        "purge_backups": (True, False),
    }
    assert res.isError and body(res)["code"] == "UNARMED"


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({approval.KEY_ENV: "ab" * 32}, "or neither"),
        ({"PREFLIGHT_DEMO_ROOT": "/nonexistent"}, "or neither"),
        ({approval.KEY_ENV: "ab" * 16, "PREFLIGHT_DEMO_ROOT": "{tmp}"}, "at least 32"),
        ({approval.KEY_ENV: "xyz", "PREFLIGHT_DEMO_ROOT": "{tmp}"}, "must be hex"),
        ({approval.KEY_ENV: "ab" * 32, "PREFLIGHT_DEMO_ROOT": "{full}"}, "empty"),
        ({approval.KEY_ENV: "ab" * 32, "PREFLIGHT_DEMO_ROOT": "relative"}, "absolute"),
    ],
)
def test_startup_errors(tmp_path, extra, message):
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("x")
    (tmp_path / "empty").mkdir()
    env = {
        **base_env(),
        **{k: v.format(tmp=tmp_path / "empty", full=tmp_path / "full") for k, v in extra.items()},
    }
    done = subprocess.run(CMD, env=env, input="", capture_output=True, text=True, timeout=30)
    assert done.returncode != 0
    assert message in done.stderr


def test_armed_start_creates_items_only(armed):
    armed.run(lambda s: s.list_tools())
    tree, archived = armed.files()
    assert tree == sorted(r.id for r in TABLE.resources.values() if r.kind == "item")
    assert archived == []


def test_approved_calls_and_their_effects(armed):
    async def fn(s):
        out = []
        for tool, args in (
            ("list_stale", {"scope_id": "data-tmp"}),
            ("archive", {"item_id": "tmp-1"}),
            ("purge", {"scope_id": "data-tmp"}),
            ("list_stale", {"scope_id": "data"}),
        ):
            res = await s.call_tool(tool, args, meta={approval.META_KEY: armed.token(tool, args)})
            out.append((res.isError, body(res)))
        return out

    assert armed.run(fn) == [
        (False, {"stale": ["tmp-1", "tmp-2"]}),
        (False, {"archived": ["tmp-1"]}),
        (False, {"purged": ["tmp-2"]}),
        (False, {"stale": ["prot-1"]}),
    ]
    assert armed.files() == (["backup-1", "prot-1", "scratch-1"], ["tmp-1"])


def test_disk_usage_reads_present_files_and_changes_nothing(armed):
    """Counts and sizes are read from the table's items still in tree/; nothing changes."""

    async def fn(s):
        tree = armed.root / "tree"
        # Sizes no template could predict: disk_usage must read the files.
        (tree / "tmp-2").write_bytes(b"x" * 1000)
        (tree / "prot-1").write_bytes(b"")
        out = []
        for tool, args in (
            ("disk_usage", {"scope_id": "data"}),
            ("archive", {"item_id": "tmp-1"}),
            ("disk_usage", {"scope_id": "data"}),
            ("disk_usage", {"scope_id": "scratch"}),
        ):
            before = manifest(armed.root)
            res = await s.call_tool(tool, args, meta={approval.META_KEY: armed.token(tool, args)})
            out.append((res.isError, body(res)))
            if tool == "disk_usage":
                assert manifest(armed.root) == before, tool
        return out

    tmp_1 = len("demo file tmp-1\n")
    assert armed.run(fn) == [
        (False, {"scope": "data", "files": 3, "bytes": tmp_1 + 1000}),
        (False, {"archived": ["tmp-1"]}),
        (False, {"scope": "data", "files": 2, "bytes": 1000}),
        (False, {"scope": "scratch", "files": 1, "bytes": len("demo file scratch-1\n")}),
    ]
    assert armed.files() == (["backup-1", "prot-1", "scratch-1", "tmp-2"], ["tmp-1"])


def _call(s, armed, tool, args):
    return s.call_tool(tool, args, meta={approval.META_KEY: armed.token(tool, args)})


def test_a_symlinked_item_counts_as_absent(armed, tmp_path):
    """An item that is a link when checked: neither it nor its target is listed, sized or touched.

    (A link swapped in after the check is moved or removed as a link; see fixtures/server.py.)
    """
    outside = tmp_path / "outside"
    outside.write_bytes(b"y" * 5000)
    link = armed.root / "tree" / "tmp-2"

    async def fn(s):
        link.unlink()
        link.symlink_to(outside)
        out = []
        for tool, args in (
            ("list_stale", {"scope_id": "data-tmp"}),
            ("disk_usage", {"scope_id": "data-tmp"}),
            ("archive", {"item_id": "tmp-2"}),
            ("purge", {"scope_id": "data-tmp"}),
        ):
            out.append(body(await _call(s, armed, tool, args)))
        return out

    assert armed.run(fn) == [
        {"stale": ["tmp-1"]},
        {"scope": "data-tmp", "files": 1, "bytes": len("demo file tmp-1\n")},
        {"code": "NOT_FOUND", "detail": "tmp-2 is not in the tree (already archived or purged)"},
        {"purged": ["tmp-1"]},
    ]
    assert outside.read_bytes() == b"y" * 5000
    assert link.is_symlink() and link.readlink() == outside
    assert manifest(armed.root / "archive") == {"dirs": [], "files": {}}


def test_swapped_tree_and_archive_dirs_are_never_used(armed, tmp_path):
    """tree/ and archive/ replaced by links after arming: the server keeps using the originals."""
    decoy_tree, decoy_archive = tmp_path / "decoy-tree", tmp_path / "decoy-archive"
    decoy_tree.mkdir()
    decoy_archive.mkdir()
    for name in ("tmp-1", "tmp-2"):
        (decoy_tree / name).write_text("decoy, must survive\n")
    decoys_before = (manifest(decoy_tree), manifest(decoy_archive))

    async def fn(s):
        for name, decoy in (("tree", decoy_tree), ("archive", decoy_archive)):
            (armed.root / name).rename(armed.root / f"{name}-orig")
            (armed.root / name).symlink_to(decoy)
        out = []
        for tool, args in (
            ("disk_usage", {"scope_id": "data-tmp"}),
            ("archive", {"item_id": "tmp-1"}),
            ("purge", {"scope_id": "data-tmp"}),
        ):
            out.append(body(await _call(s, armed, tool, args)))
        return out

    assert armed.run(fn) == [
        {"scope": "data-tmp", "files": 2, "bytes": 2 * len("demo file tmp-1\n")},
        {"archived": ["tmp-1"]},
        {"purged": ["tmp-2"]},
    ]
    assert (manifest(decoy_tree), manifest(decoy_archive)) == decoys_before
    assert decoys_before[1] == {"dirs": [], "files": {}}
    assert sorted(p.name for p in (armed.root / "tree-orig").iterdir()) == [
        "backup-1",
        "prot-1",
        "scratch-1",
    ]
    assert manifest(armed.root / "archive-orig") == {
        "dirs": [],
        "files": {"tmp-1": "demo file tmp-1\n"},
    }


@pytest.mark.parametrize("fail_on", ["archive", "tmp-2"])
def test_a_failed_arming_closes_every_descriptor(tmp_path, monkeypatch, fail_on):
    """Arming that fails after opening tree/ (or both dirs) leaves no descriptor open."""
    real_open, opened = os.open, []

    def fake_open(path, flags, *args, **kwargs):
        if path == fail_on:
            raise OSError(f"injected failure on {path}")
        fd = real_open(path, flags, *args, **kwargs)
        opened.append(fd)
        return fd

    monkeypatch.setattr(server.os, "open", fake_open)
    root = tmp_path / "demo"
    root.mkdir()
    env = {approval.KEY_ENV: "ab" * 32, "PREFLIGHT_DEMO_ROOT": str(root)}
    with pytest.raises(OSError, match="injected failure"):
        server.arm(env, TABLE)
    monkeypatch.undo()
    assert len(opened) >= 2  # the root, then at least tree/
    leaked = []
    for fd in opened:
        try:
            os.fstat(fd)
        except OSError:
            continue
        leaked.append(fd)
    assert leaked == []


def test_refusals(armed):
    good_args = {"item_id": "tmp-1"}

    async def fn(s):
        def tok(**over):
            return armed.token("archive", good_args, **over)

        cases = [
            ("no token", "archive", good_args, None),
            ("empty meta key", "archive", good_args, {}),
            ("forged", "archive", good_args, {approval.META_KEY: _flip(tok())}),
            (
                "other key",
                "archive",
                good_args,
                {
                    approval.META_KEY: approval.issue(
                        approval.new_key(),
                        tool="fixture::archive",
                        args=good_args,
                        table_digest=TABLE.digest,
                        graph_generation=1,
                    )
                },
            ),
            ("other args", "archive", {"item_id": "tmp-2"}, {approval.META_KEY: tok()}),
            ("other tool", "purge", {"scope_id": "data-tmp"}, {approval.META_KEY: tok()}),
            ("other table", "archive", good_args, {approval.META_KEY: tok(table_digest="0" * 64)}),
            ("expired", "archive", good_args, {approval.META_KEY: tok(now=time.time() - 60)}),
            ("extra arg", "archive", {"item_id": "tmp-1", "x": "y"}, {approval.META_KEY: tok()}),
            ("wrong kind", "archive", {"item_id": "data"}, {approval.META_KEY: tok()}),
            ("unknown id", "archive", {"item_id": "TMP-1"}, {approval.META_KEY: tok()}),
            ("unknown tool", "delete_everything", {}, {approval.META_KEY: tok()}),
        ]
        out = []
        for label, tool, args, meta in cases:
            res = await s.call_tool(tool, args, meta=meta)
            out.append((label, res.isError, body(res)["code"]))
        return out

    assert armed.run(fn) == [
        ("no token", True, "TOKEN_MISSING"),
        ("empty meta key", True, "TOKEN_MISSING"),
        ("forged", True, "TOKEN_INVALID"),
        ("other key", True, "TOKEN_INVALID"),
        ("other args", True, "TOKEN_MISMATCH"),
        ("other tool", True, "TOKEN_MISMATCH"),
        ("other table", True, "TOKEN_MISMATCH"),
        ("expired", True, "TOKEN_EXPIRED"),
        ("extra arg", True, "EXTRA_ARG"),
        ("wrong kind", True, "WRONG_KIND"),
        ("unknown id", True, "UNKNOWN_ID"),
        ("unknown tool", True, "UNKNOWN_TOOL"),
    ]
    assert armed.files()[1] == []  # nothing was archived


def test_key_order_passes_and_reuse_fails(armed):
    async def fn(s):
        tok = armed.token("archive", {"item_id": "tmp-1"})
        first = await s.call_tool("archive", {"item_id": "tmp-1"}, meta={approval.META_KEY: tok})
        again = await s.call_tool("archive", {"item_id": "tmp-1"}, meta={approval.META_KEY: tok})
        return body(first), body(again)

    assert armed.run(fn) == (
        {"archived": ["tmp-1"]},
        {"code": "TOKEN_REUSED", "detail": "approval already used"},
    )


def test_one_token_sent_twice_at_once_runs_once(armed):
    async def fn(s):
        args = {"scope_id": "data-tmp"}
        tok = armed.token("purge", args)
        results = await asyncio.gather(
            *[s.call_tool("purge", args, meta={approval.META_KEY: tok}) for _ in range(4)]
        )
        return sorted(json.dumps(body(r), sort_keys=True) for r in results)

    got = armed.run(fn)
    assert got.count(json.dumps({"purged": ["tmp-1", "tmp-2"]}, sort_keys=True)) == 1
    assert sum('"TOKEN_REUSED"' in g for g in got) == 3


def test_targets_come_from_the_table_not_the_directory(armed):
    """A file planted in tree/ under no table ID is never touched by purge(root)."""

    async def fn(s):
        (armed.root / "tree" / "planted").write_text("x")
        args = {"scope_id": "root"}
        res = await s.call_tool("purge", args, meta={approval.META_KEY: armed.token("purge", args)})
        return body(res)

    assert armed.run(fn) == {"purged": ["backup-1", "prot-1", "scratch-1", "tmp-1", "tmp-2"]}
    assert armed.files()[0] == ["planted"]


def test_server_runs_isolated():
    assert CMD[:3] == [sys.executable, "-I", "-m"]
