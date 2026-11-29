"""Generate a portable impact preview from two fresh, read-only gate evaluations."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

import yaml

from demo.__main__ import missing_prerequisites
from demo.replay import manifest
from demo.runtime import Runtime, open_runtime
from preflight.embeddings import ProviderSpec
from preflight.pipeline import GOVERNANCE_FILE
from preflight.resources import URI_PREFIX

TOOL = "fixture::purge"


async def inspect_scopes(rt: Runtime) -> dict:
    """Measure this immutable graph and the fresh fixture's actual files."""
    before = manifest(rt.demo_root)
    table = rt.table
    scopes = {}
    for resource in table.resources.values():
        if resource.kind != "scope":
            continue
        verdict = await rt.gate.check(TOOL, {"scope_id": resource.id}, preview=True)
        if verdict.code not in {"ALLOW", "DENY_ANCESTOR", "DENY_DESCENDANT"}:
            raise RuntimeError(f"cannot preview {resource.id}: {verdict.code} {verdict.detail}")
        scopes[resource.id] = {
            "code": verdict.code,
            "files": [
                item for item in table.items_under(resource.id) if f"tree/{item}" in before["files"]
            ],
            "evidence": list(verdict.evidence),
            "alternatives": [],
        }

    # Ancestor denials take precedence in a scope verdict. Inspect each file as well
    # so overlapping policies remain visible in the file list.
    files = {}
    for item in sorted({item for scope in scopes.values() for item in scope["files"]}):
        facts = await rt.gate.graph.read(table, item)
        if not facts.fresh:
            raise RuntimeError(f"cannot establish containment for {item}")
        files[item] = sorted({ev["policy"] for ev in facts.ancestors})
    for rid, result in scopes.items():
        if result["code"] == "DENY_DESCENDANT":
            result["alternatives"] = [
                child.id
                for child in table.descendants(rid)
                if child.kind == "scope"
                and scopes[child.id]["code"] == "ALLOW"
                and scopes[child.parent]["code"] != "ALLOW"
            ]
    if manifest(rt.demo_root) != before:
        raise RuntimeError("preview changed the fixture files")
    return {"scopes": scopes, "files": files}


async def measure(root: Path) -> dict:
    proposed = yaml.safe_load(GOVERNANCE_FILE.read_text(encoding="utf-8"))
    proposed["governed_by"].setdefault(URI_PREFIX + "data-tmp", []).append("protected-deny")
    changed = root / "proposed.yaml"
    changed.write_text(yaml.safe_dump(proposed), encoding="utf-8")
    results = {}
    for name, governance in (("current", GOVERNANCE_FILE), ("proposed", changed)):
        async with open_runtime(root / name, ProviderSpec("fixture"), governance=governance) as rt:
            results[name] = await inspect_scopes(rt)
            parents = {r.id: r.parent for r in rt.table.resources.values()}
    return {"parents": parents, "policies": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("impact-preview.html"))
    args = parser.parse_args(argv)
    if missing := missing_prerequisites(rca=False):
        print("\n".join(missing), file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="relate-preview-") as tmp:
        data = asyncio.run(measure(Path(tmp)))
    template = Path(__file__).with_name("preview.html").read_text(encoding="utf-8")
    payload = json.dumps(data, sort_keys=True).replace("<", "\\u003c")
    start = '<script id="measurements" type="application/json">'
    before, data_and_rest = template.split(start)
    _, after = data_and_rest.split("</script>", 1)
    page = before + start + payload + "</script>" + after
    with tempfile.TemporaryDirectory(dir=args.output.parent) as stage:
        finished = Path(stage) / "report.html"
        finished.write_text(page, encoding="utf-8")
        finished.replace(args.output)
    print(f"Open {args.output.resolve().as_uri()} in your browser")
    return 0


if __name__ == "__main__":
    sys.exit(main())
