"""The offline report is a measurement of both policy graphs on a fresh fixture."""

import asyncio
import json
from pathlib import Path

import pytest

from demo.preview import measure


@pytest.mark.relate
def test_shipped_preview_matches_both_policy_stores(tmp_path, monkeypatch):
    # A relative root: the proposed governance file must still be found from the
    # work directory toolgraph runs in.
    monkeypatch.chdir(tmp_path)
    measured = asyncio.run(measure(Path(".")))
    page = (Path(__file__).resolve().parents[1] / "demo" / "preview.html").read_text()
    data = page.split('<script id="measurements" type="application/json">')[1].split("</script>")[0]
    assert json.loads(data) == measured
    current, proposed = (measured["policies"][key] for key in ("current", "proposed"))
    data = current["scopes"]["data"]
    assert data["code"] == "DENY_DESCENDANT"
    assert data["files"] == ["prot-1", "tmp-1", "tmp-2"]
    assert data["alternatives"] == ["data-tmp"]
    assert current["files"]["prot-1"] == ["protected-deny"]
    assert current["scopes"]["data-tmp"]["code"] == "ALLOW"
    assert proposed["scopes"]["data-tmp"]["code"] == "DENY_ANCESTOR"
    assert proposed["scopes"]["data"]["alternatives"] == []
    assert proposed["files"]["tmp-1"] == ["protected-deny"]
    for variant in ("current", "proposed"):
        root = tmp_path / variant / "demo-root"
        assert sorted(p.name for p in (root / "tree").iterdir()) == [
            "backup-1",
            "prot-1",
            "scratch-1",
            "tmp-1",
            "tmp-2",
        ]
        assert list((root / "archive").iterdir()) == []
