"""Argument shape and value checks shared by the gate and the fixture server.

``check_arguments(spec, args, table)`` takes ``spec`` = {param: target_kind}
and returns ``None`` or the first failure as ``(code, detail)``, in this order:

1. ``TYPE_ERROR`` if ``args`` is not a mapping
2. ``MISSING_ARG`` (a declared param is absent), then ``EXTRA_ARG``
3. per param, sorted by name: ``ARRAY_ARG`` for a list, ``TYPE_ERROR`` for
   any other non-string, ``UNKNOWN_ID`` for a string that is not a valid ID or
   not in the table, ``WRONG_KIND`` when the ID names the other kind
"""

from __future__ import annotations

from collections.abc import Mapping

from preflight.resources import ResourceTable, valid_id


def check_arguments(
    spec: Mapping[str, str], args: object, table: ResourceTable
) -> tuple[str, str] | None:
    if not isinstance(args, Mapping):
        return "TYPE_ERROR", "arguments must be an object"
    missing = sorted(set(spec) - set(args))
    if missing:
        return "MISSING_ARG", f"missing argument(s): {', '.join(missing)}"
    extra = sorted(str(k) for k in set(args) - set(spec))
    if extra:
        return "EXTRA_ARG", f"undeclared argument(s): {', '.join(extra)}"
    for param in sorted(spec):
        value = args[param]
        if isinstance(value, list):
            return "ARRAY_ARG", f"{param}: arrays are not supported"
        if not isinstance(value, str):
            return "TYPE_ERROR", f"{param}: expected a resource ID string"
        if not valid_id(value) or value not in table:
            return "UNKNOWN_ID", f"{param}: {value!r} is not a resource ID in the table"
        kind = table.resources[value].kind
        if kind != spec[param]:
            return "WRONG_KIND", f"{param}: {value} is a {kind}, expected a {spec[param]}"
    return None
