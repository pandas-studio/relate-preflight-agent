"""The one-row contract of TARGET_STATEMENT, checked without a server (preflight/containment.py)."""

from __future__ import annotations

import pytest

from preflight.containment import ContainmentQueryError, interpret, target_params
from preflight.resources import load_table

U = "demo://resource/"
TABLE = load_table()
EDGES = [[p, c] for p, c in TABLE.edges()]


def row(**over):
    base = {"fresh": True, "found": True, "edges": EDGES, "up": [], "down": []}
    base.update(over)
    return base


def test_exact_tree_is_fresh():
    assert interpret([row()], TABLE, "data-tmp").fresh is True
    assert interpret([row(edges=list(reversed(EDGES)))], TABLE, "data-tmp").fresh is True


@pytest.mark.parametrize(
    "over",
    [
        {"edges": EDGES[1:]},
        {"edges": EDGES + [[U + "backups", U + "root"]]},
        {"edges": EDGES + [[None, U + "data"]]},
        {"edges": []},
        {"found": False},
        {"fresh": False},
    ],
)
def test_topology_or_state_mismatch_is_not_fresh(over):
    assert interpret([row(**over)], TABLE, "data-tmp").fresh is False


@pytest.mark.parametrize(
    "records",
    [
        [],
        [row(), row()],
        [{k: v for k, v in row().items() if k != "down"}],
        [row(fresh=None)],
        [row(found="true")],
        [row(up=[{"at": None, "policy": None}])],
        [row(up=[{"at": U + "x"}])],
        [row(up=[{"at": U + "x", "policy": "p", "extra": 1}])],
        [row(up=None)],
        [row(edges=None)],
        [row(edges=[[U + "a"]])],
        [row(edges=[[U + "a", 1]])],
        [row(edges=["ab"])],
    ],
)
def test_interpret_rejects_off_contract_rows(records):
    with pytest.raises(ContainmentQueryError):
        interpret(records, TABLE, "data-tmp")


def test_interpret_sorts_evidence():
    down = [
        {"at": U + "b", "policy": "z"},
        {"at": U + "a", "policy": "y"},
        {"at": U + "a", "policy": "x"},
    ]
    assert interpret([row(down=down)], TABLE, "data-tmp").descendants == (
        {"at": U + "a", "policy": "x"},
        {"at": U + "a", "policy": "y"},
        {"at": U + "b", "policy": "z"},
    )


def test_target_params_carry_no_caller_flags():
    assert target_params(TABLE, "tmp-1") == {
        "state_id": "demo",
        "table_digest": TABLE.digest,
        "uri": U + "tmp-1",
    }
