"""The resource table (fixtures/resources.yaml): resource IDs, their tree, and its digest.

Tool arguments name resources by ID, never by path. An ID is valid only when it
matches ``ID_PATTERN`` exactly: no case folding, trimming or Unicode
normalization, so ``TMP-1``, ``" tmp-1"`` and ``"tmp-1\\n"`` are simply not IDs.

The table is validated every time it is loaded, and any violation is a
``TableError`` (the pipeline stops):

- top-level ``resources`` list; each entry has exactly ``id``, ``parent``, ``kind``
- IDs are valid and unique; ``kind`` is ``scope`` or ``item``
- exactly one root (``parent: null``), and it is a scope
- every parent exists and is a scope (so items have no children)
- no cycles, and no entry deeper than ``CONTAINMENT_DEPTH`` below the root,
  because the gate's graph queries look exactly that far
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from preflight.paths import REPO

TABLE_FILE = REPO / "fixtures" / "resources.yaml"
URI_PREFIX = "demo://resource/"
CONTAINMENT_DEPTH = 16
ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,62}", re.ASCII)
KINDS = ("scope", "item")
_ENTRY_KEYS = {"id", "parent", "kind"}


class TableError(ValueError):
    pass


def valid_id(value: object) -> bool:
    return isinstance(value, str) and ID_PATTERN.fullmatch(value) is not None


def uri(resource_id: str) -> str:
    return URI_PREFIX + resource_id


@dataclass(frozen=True)
class Resource:
    id: str
    parent: str | None
    kind: str

    @property
    def uri(self) -> str:
        return uri(self.id)


@dataclass(frozen=True)
class ResourceTable:
    resources: Mapping[str, Resource]
    digest: str

    def __contains__(self, resource_id: object) -> bool:
        return isinstance(resource_id, str) and resource_id in self.resources

    def get(self, resource_id: str) -> Resource | None:
        return self.resources.get(resource_id)

    @property
    def uris(self) -> frozenset[str]:
        return frozenset(r.uri for r in self.resources.values())

    def edges(self) -> list[tuple[str, str]]:
        """(parent URI, child URI) for every non-root entry, sorted."""
        return sorted(
            (uri(r.parent), r.uri) for r in self.resources.values() if r.parent is not None
        )

    def descendants(self, resource_id: str) -> Iterator[Resource]:
        """Every entry below ``resource_id`` (not itself), in table order."""
        for r in self.resources.values():
            if r.id != resource_id and resource_id in self._ancestors(r.id):
                yield r

    def items_under(self, resource_id: str) -> list[str]:
        """Item IDs at or below ``resource_id``, sorted."""
        own = self.resources[resource_id]
        found = [r.id for r in self.descendants(resource_id) if r.kind == "item"]
        if own.kind == "item":
            found.append(own.id)
        return sorted(found)

    def _ancestors(self, resource_id: str) -> list[str]:
        chain = []
        parent = self.resources[resource_id].parent
        while parent is not None:
            chain.append(parent)
            parent = self.resources[parent].parent
        return chain


def _digest(entries: list[dict]) -> str:
    rows = sorted(entries, key=lambda e: e["id"])
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_table(data: object) -> ResourceTable:
    if not isinstance(data, dict) or set(data) != {"resources"}:
        raise TableError("the table must be a mapping with exactly one key, 'resources'")
    entries = data["resources"]
    if not isinstance(entries, list) or not entries:
        raise TableError("'resources' must be a non-empty list")
    resources: dict[str, Resource] = {}
    for n, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != _ENTRY_KEYS:
            raise TableError(f"entry {n}: needs exactly the keys id, parent, kind")
        rid, parent, kind = entry["id"], entry["parent"], entry["kind"]
        if not valid_id(rid):
            raise TableError(f"entry {n}: invalid id {rid!r}")
        if rid in resources:
            raise TableError(f"duplicate id {rid!r}")
        if parent is not None and not valid_id(parent):
            raise TableError(f"{rid}: invalid parent {parent!r}")
        if kind not in KINDS:
            raise TableError(f"{rid}: kind must be one of {KINDS}, not {kind!r}")
        resources[rid] = Resource(rid, parent, kind)

    roots = [r for r in resources.values() if r.parent is None]
    if len(roots) != 1:
        raise TableError(f"exactly one root (parent: null) is required, found {len(roots)}")
    if roots[0].kind != "scope":
        raise TableError(f"the root {roots[0].id!r} must be a scope")
    for r in resources.values():
        if r.parent is None:
            continue
        parent = resources.get(r.parent)
        if parent is None:
            raise TableError(f"{r.id}: parent {r.parent!r} is not in the table")
        if parent.kind != "scope":
            raise TableError(f"{r.id}: parent {r.parent!r} is an item; items have no children")
    for r in resources.values():
        seen = {r.id}
        depth = 0
        parent = r.parent
        while parent is not None:
            if parent in seen:
                raise TableError(f"{r.id}: cycle through {parent!r}")
            seen.add(parent)
            depth += 1
            if depth > CONTAINMENT_DEPTH:
                raise TableError(f"{r.id}: deeper than {CONTAINMENT_DEPTH} below the root")
            parent = resources[parent].parent
    return ResourceTable(resources, _digest([dict(e) for e in entries]))


def load_table(path: Path = TABLE_FILE) -> ResourceTable:
    return parse_table(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
