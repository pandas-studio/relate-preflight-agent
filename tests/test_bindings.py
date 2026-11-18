"""Argument bindings (preflight/bindings.py) and their agreement with the fixture server."""

from __future__ import annotations

import copy

import pytest
import yaml

from fixtures.server import TOOLS
from preflight.bindings import BindingError, load_bindings, parse_bindings
from preflight.pipeline import GOVERNANCE_FILE

GOOD = {
    "bindings": [
        {
            "tool": "s::a",
            "param": "item_id",
            "kind": "resource_id",
            "target_kind": "item",
            "scope": "single",
        },
        {
            "tool": "s::b",
            "param": "scope_id",
            "kind": "resource_id",
            "target_kind": "scope",
            "scope": "recursive",
        },
    ],
    "no_args": [{"tool": "s::c", "target": "backups"}],
}


def variant(mutate):
    data = copy.deepcopy(GOOD)
    mutate(data)
    return data


def test_parse_good():
    b = parse_bindings(GOOD)
    assert b.for_tool("s::a")["item_id"].recursive is False
    assert b.for_tool("s::b")["scope_id"].recursive is True
    assert b.for_tool("s::c") == {}
    assert b.fixed == {"s::c": "backups"}
    assert b.for_tool("s::d") is None


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.pop("no_args"), "exactly the keys"),
        (lambda d: d.update(extra=[]), "exactly the keys"),
        (lambda d: d.update(bindings={}), "must be lists"),
        (lambda d: d["bindings"][0].pop("scope"), "needs exactly the keys"),
        (lambda d: d["bindings"][0].update(tool="plain"), "server::tool"),
        (lambda d: d["bindings"][0].update(param=""), "server::tool"),
        (lambda d: d["bindings"][0].update(kind="path"), "kind must be resource_id"),
        (lambda d: d["bindings"][0].update(scope="recursive"), "item/single or scope/recursive"),
        (lambda d: d["bindings"][1].update(scope="single"), "item/single or scope/recursive"),
        (lambda d: d["bindings"][0].update(target_kind="dir"), "item/single or scope/recursive"),
        (lambda d: d["bindings"].append(copy.deepcopy(d["bindings"][0])), "bound twice"),
        (lambda d: d["no_args"].append({"tool": "s::a", "target": "x"}), "both bound"),
        (lambda d: d["no_args"].append({"tool": "plain", "target": "x"}), "not a server::tool"),
        (lambda d: d["no_args"].append("s::d"), "exactly the keys tool and target"),
        (lambda d: d["no_args"].append({"tool": "s::d"}), "exactly the keys tool and target"),
        (lambda d: d["no_args"].append({"tool": "s::d", "target": ""}), "resource ID"),
    ],
)
def test_invalid(mutate, message):
    with pytest.raises(BindingError, match=message):
        parse_bindings(variant(mutate))


def test_repo_bindings_match_the_fixture_server():
    bindings = load_bindings()
    declared = {
        key: {param: b.target_kind for param, b in params.items()}
        for key, params in bindings.params.items()
    }
    served = {spec.key: dict(spec.params) for spec in TOOLS.values()}
    assert declared == served
    assert dict(bindings.fixed) == {
        spec.key: spec.fixed_target for spec in TOOLS.values() if spec.fixed_target
    }
    assert all(spec.fixed_target for spec in TOOLS.values() if not spec.params)


def test_governance_grants_and_maps_every_fixture_tool():
    gov = yaml.safe_load(GOVERNANCE_FILE.read_text())
    keys = sorted(spec.key for spec in TOOLS.values())
    assert sorted(g["tool"] for g in gov["grants"]) == keys
    assert sorted(a["tool"] for a in gov["data_access"]) == keys
