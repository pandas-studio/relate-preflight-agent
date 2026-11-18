"""Argument bindings (fixtures/arg_bindings.yaml): which tool arguments name which resources.

Validated on load (``BindingError``):

- top level has exactly ``bindings`` and ``no_args``
- each binding has exactly ``tool, param, kind, target_kind, scope``; ``kind``
  is ``resource_id``; ``target_kind`` is ``item`` or ``scope``; ``scope`` is
  ``single`` or ``recursive``
- in this demo ``single`` pairs only with ``item`` and ``recursive`` only with
  ``scope`` (a recursive check on an item has nothing below it; a single check
  on a scope would skip the DENY below it)
- no (tool, param) twice, and no tool both bound and listed under ``no_args``
- each ``no_args`` entry is ``{tool, target}``: the one resource the tool acts
  on. The gate checks that target recursively, like a recursive argument,
  because toolgraph alone does not see a DENY inherited through CONTAINS.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from preflight.paths import REPO

BINDINGS_FILE = REPO / "fixtures" / "arg_bindings.yaml"
_BINDING_KEYS = {"tool", "param", "kind", "target_kind", "scope"}
_PAIRS = {("item", "single"), ("scope", "recursive")}


class BindingError(ValueError):
    pass


@dataclass(frozen=True)
class Binding:
    tool: str
    param: str
    target_kind: str
    scope: str

    @property
    def recursive(self) -> bool:
        return self.scope == "recursive"


@dataclass(frozen=True)
class Bindings:
    """``params[tool]`` maps each argument name to its binding; a no-args tool maps to {}
    and has its fixed target in ``fixed[tool]``."""

    params: Mapping[str, Mapping[str, Binding]]
    fixed: Mapping[str, str] = field(default_factory=dict)

    def for_tool(self, tool: str) -> Mapping[str, Binding] | None:
        return self.params.get(tool)


def parse_bindings(data: object) -> Bindings:
    if not isinstance(data, dict) or set(data) != {"bindings", "no_args"}:
        raise BindingError("the file must have exactly the keys bindings and no_args")
    rows, no_args = data["bindings"], data["no_args"]
    if not isinstance(rows, list) or not isinstance(no_args, list):
        raise BindingError("bindings and no_args must be lists")
    params: dict[str, dict[str, Binding]] = {}
    for n, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != _BINDING_KEYS:
            raise BindingError(f"binding {n}: needs exactly the keys {sorted(_BINDING_KEYS)}")
        tool, param = row["tool"], row["param"]
        if not isinstance(tool, str) or "::" not in tool or not isinstance(param, str) or not param:
            raise BindingError(f"binding {n}: tool must be a server::tool key and param a name")
        if row["kind"] != "resource_id":
            raise BindingError(f"{tool}.{param}: kind must be resource_id")
        pair = (row["target_kind"], row["scope"])
        if pair not in _PAIRS:
            raise BindingError(
                f"{tool}.{param}: target_kind/scope must be item/single or scope/recursive, "
                f"not {pair[0]}/{pair[1]}"
            )
        if param in params.get(tool, {}):
            raise BindingError(f"{tool}.{param}: bound twice")
        params.setdefault(tool, {})[param] = Binding(tool, param, *pair)
    fixed: dict[str, str] = {}
    for n, entry in enumerate(no_args):
        if not isinstance(entry, dict) or set(entry) != {"tool", "target"}:
            raise BindingError(f"no_args {n}: needs exactly the keys tool and target")
        tool, target = entry["tool"], entry["target"]
        if not isinstance(tool, str) or "::" not in tool:
            raise BindingError(f"no_args: {tool!r} is not a server::tool key")
        if not isinstance(target, str) or not target:
            raise BindingError(f"{tool}: target must be a resource ID")
        if tool in params:
            raise BindingError(f"{tool}: both bound and listed under no_args")
        params[tool] = {}
        fixed[tool] = target
    return Bindings(params, fixed)


def load_bindings(path: Path = BINDINGS_FILE) -> Bindings:
    return parse_bindings(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
