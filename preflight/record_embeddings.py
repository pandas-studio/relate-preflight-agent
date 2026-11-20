"""Record the committed embedding fixture from OpenAI, once, outside the pipeline.

``fixture_texts()`` is every text a replay, a test or the recall probe embeds:
each fixture tool description, each ``search_tools`` query and translation in
the replay files (``demo/replays``, recursively, ``.yaml`` and ``.yml``), the
ranked and embedded queries in ``tests/oracle/search.yaml`` and each case's
query and translation in ``spikes/recall_cases.yaml``. A test that embeds a text with the committed
fixture takes it from one of these files. Recording embeds all of them in one request to
``text-embedding-3-small`` and writes ``fixtures/embeddings.json`` with
``source: recorded``; the tests check that the committed file holds exactly
this set, so a new query without a new recording fails there, not in a replay.

The key comes from ``.env`` only (``preflight/apikey.py``) and is never
printed. This is the only step that sends the fixture texts to OpenAI.

Run: ``scripts/record-embeddings`` (writes the fixture), or with ``--check``
to compare the committed fixture with ``fixture_texts()`` without connecting.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import yaml

from fixtures.server import TOOLS
from preflight.apikey import OPENAI, read_key
from preflight.embeddings import (
    DIMENSIONS,
    FIXTURE_FILE,
    MODEL,
    EmbeddingError,
    FixtureProvider,
    LiveProvider,
    text_sha256,
)
from preflight.paths import REPO

REPLAYS = REPO / "demo" / "replays"
SEARCH_CASES = REPO / "tests" / "oracle" / "search.yaml"
RECALL_CASES = REPO / "spikes" / "recall_cases.yaml"


def _load(path: Path):
    return yaml.safe_load(path.read_text("utf-8"))


def replay_queries(replays: Path = REPLAYS) -> list[str]:
    """Every ``search_tools`` query and translation a scripted model turn sends, in order."""
    out = []
    paths = sorted(p for p in replays.rglob("*") if p.suffix in (".yaml", ".yml"))
    for path in paths:
        for thread in _load(path)["threads"]:
            for step in thread["steps"]:
                for call in step.get("ai", {}).get("tool_calls", []):
                    if call["name"] == "search_tools":
                        out.append(call["args"]["query"])
                        if "translation" in call["args"]:
                            out.append(call["args"]["translation"])
    return out


def fixture_texts() -> list[str]:
    """The fixture's texts: unique, in code-point order."""
    texts = [t.description for t in TOOLS.values()]
    texts += replay_queries()
    search_cases = _load(SEARCH_CASES)
    texts += [row["query"] for row in search_cases["ranked"]]
    texts += list(search_cases["embedded"].values())
    for row in _load(RECALL_CASES)["cases"]:
        texts += [row["query"], row["translation"]]
    return sorted(set(texts))


def encode_vector(vector: list[float]) -> str:
    if len(vector) != DIMENSIONS:
        raise EmbeddingError(f"expected {DIMENSIONS} values, got {len(vector)}")
    return base64.b64encode(struct.pack(f"<{DIMENSIONS}f", *vector)).decode("ascii")


def recorded_doc(texts: list[str], provider) -> dict:
    """The fixture document for ``texts``, embedded by ``provider`` in one call."""
    if not texts or len(set(texts)) != len(texts):
        raise EmbeddingError("the texts must be non-empty and unique")
    vectors = provider.embed(texts)
    if len(vectors) != len(texts):
        raise EmbeddingError(f"expected {len(texts)} embeddings, got {len(vectors)}")
    return {
        "source": "recorded",
        "model": MODEL,
        "dimensions": DIMENSIONS,
        "entries": [
            {"sha256": text_sha256(t), "text": t, "vector": encode_vector(v)}
            for t, v in zip(texts, vectors, strict=True)
        ],
    }


def dump(doc: dict) -> bytes:
    return (json.dumps(doc, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def write_fixture(doc: dict, path: Path = FIXTURE_FILE) -> str:
    """Write ``doc`` through a temporary file in the same directory; return the file's SHA-256.

    The written file must load as a fixture before it replaces the old one.
    """
    data = dump(doc)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    try:
        FixtureProvider(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def coverage(path: Path = FIXTURE_FILE) -> tuple[list[str], list[str]]:
    """``(missing, extra)``: texts the fixture lacks, and texts it holds that nothing embeds."""
    held = {e["text"] for e in json.loads(path.read_bytes())["entries"]}
    needed = set(fixture_texts())
    return sorted(needed - held), sorted(held - needed)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--check"]:
        FixtureProvider(FIXTURE_FILE)
        missing, extra = coverage()
        for text in missing:
            print(f"missing: {text}")
        for text in extra:
            print(f"extra: {text}")
        sys.exit(1 if missing or extra else 0)
    if argv:
        sys.exit("usage: scripts/record-embeddings [--check]")
    key = read_key(name=OPENAI)
    if key is None:
        sys.exit(f"{OPENAI} is not in .env; nothing was recorded")
    texts = fixture_texts()
    digest = write_fixture(recorded_doc(texts, LiveProvider(key)))
    print(f"recorded {len(texts)} texts with {MODEL} ({DIMENSIONS} dimensions)")
    print(f"fixtures/embeddings.json sha256 {digest}")


if __name__ == "__main__":
    main()
