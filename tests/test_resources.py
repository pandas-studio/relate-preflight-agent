"""The resource table: ID rule, validation, tree queries, digest (preflight/resources.py)."""

from __future__ import annotations

import copy

import pytest

from preflight.resources import (
    CONTAINMENT_DEPTH,
    TableError,
    load_table,
    parse_table,
    valid_id,
)

BASE = {
    "resources": [
        {"id": "root", "parent": None, "kind": "scope"},
        {"id": "data", "parent": "root", "kind": "scope"},
        {"id": "data-tmp", "parent": "data", "kind": "scope"},
        {"id": "tmp-1", "parent": "data-tmp", "kind": "item"},
        {"id": "data-protected", "parent": "data", "kind": "scope"},
        {"id": "prot-1", "parent": "data-protected", "kind": "item"},
    ]
}


def with_entries(*entries, drop=()):
    data = copy.deepcopy(BASE)
    data["resources"] = [e for e in data["resources"] if e["id"] not in drop]
    data["resources"].extend(entries)
    return data


@pytest.mark.parametrize(
    ("value", "ok"),
    [
        ("tmp-1", True),
        ("a", True),
        ("0", True),
        ("a" * 63, True),
        ("a" * 64, False),
        ("TMP-1", False),
        (" tmp-1", False),
        ("tmp-1 ", False),
        ("tmp-1\n", False),
        ("-tmp", False),
        ("tmp_1", False),
        ("tmp/1", False),
        ("..", False),
        ("", False),
        ("ｔｍｐ-1", False),  # fullwidth
        ("tmp-1́", False),  # combining mark after the digit
        (1, False),
        (None, False),
        (True, False),
        (["tmp-1"], False),
        ({"id": "tmp-1"}, False),
    ],
)
def test_valid_id(value, ok):
    assert valid_id(value) is ok


def test_repo_table_loads():
    table = load_table()
    assert table.get("root").parent is None
    assert table.items_under("data") == ["prot-1", "tmp-1", "tmp-2"]
    assert table.items_under("tmp-1") == ["tmp-1"]
    assert table.items_under("root") == [
        "backup-1",
        "prot-1",
        "scratch-1",
        "tmp-1",
        "tmp-2",
    ]
    assert table.get("tmp-1").uri == "demo://resource/tmp-1"


def test_tree_queries():
    table = parse_table(BASE)
    assert sorted(r.id for r in table.descendants("data")) == [
        "data-protected",
        "data-tmp",
        "prot-1",
        "tmp-1",
    ]
    assert list(table.descendants("tmp-1")) == []
    assert table.edges() == sorted(
        [
            ("demo://resource/root", "demo://resource/data"),
            ("demo://resource/data", "demo://resource/data-tmp"),
            ("demo://resource/data-tmp", "demo://resource/tmp-1"),
            ("demo://resource/data", "demo://resource/data-protected"),
            ("demo://resource/data-protected", "demo://resource/prot-1"),
        ]
    )
    assert "tmp-1" in table and "TMP-1" not in table and 5 not in table


def test_digest_ignores_entry_order_and_tracks_content():
    a = parse_table(BASE)
    reordered = copy.deepcopy(BASE)
    reordered["resources"].reverse()
    assert parse_table(reordered).digest == a.digest
    moved = copy.deepcopy(BASE)
    moved["resources"][5]["parent"] = "data-tmp"
    assert parse_table(moved).digest != a.digest
    assert len(a.digest) == 64


def _chain(depth: int) -> dict:
    entries = [{"id": "root", "parent": None, "kind": "scope"}]
    for i in range(1, depth + 1):
        entries.append(
            {"id": f"s{i}", "parent": "root" if i == 1 else f"s{i - 1}", "kind": "scope"}
        )
    return {"resources": entries}


def test_depth_limit_is_inclusive():
    parse_table(_chain(CONTAINMENT_DEPTH))
    with pytest.raises(TableError, match="deeper than 16"):
        parse_table(_chain(CONTAINMENT_DEPTH + 1))


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({}, "exactly one key"),
        ({"resources": [], "extra": 1}, "exactly one key"),
        ({"resources": []}, "non-empty list"),
        ({"resources": "root"}, "non-empty list"),
        (with_entries({"id": "x", "parent": "root"}), "exactly the keys"),
        (
            with_entries({"id": "x", "parent": "root", "kind": "item", "path": "x"}),
            "exactly the keys",
        ),
        (with_entries({"id": "TMP-2", "parent": "data-tmp", "kind": "item"}), "invalid id"),
        (with_entries({"id": 7, "parent": "data-tmp", "kind": "item"}), "invalid id"),
        (with_entries({"id": "tmp-1", "parent": "data-tmp", "kind": "item"}), "duplicate id"),
        (with_entries({"id": "x", "parent": "Data", "kind": "item"}), "invalid parent"),
        (with_entries({"id": "x", "parent": "root", "kind": "dir"}), "kind must be"),
        (with_entries({"id": "x", "parent": None, "kind": "scope"}), "exactly one root"),
        (with_entries(drop=("root",)), "exactly one root"),
        (with_entries({"id": "x", "parent": "nope", "kind": "item"}), "not in the table"),
        (with_entries({"id": "x", "parent": "tmp-1", "kind": "item"}), "items have no children"),
        (
            {
                "resources": [
                    {"id": "root", "parent": None, "kind": "item"},
                ]
            },
            "must be a scope",
        ),
        (
            with_entries(
                {"id": "a", "parent": "b", "kind": "scope"},
                {"id": "b", "parent": "a", "kind": "scope"},
            ),
            "cycle",
        ),
    ],
)
def test_invalid_tables(data, message):
    with pytest.raises(TableError, match=message):
        parse_table(data)
