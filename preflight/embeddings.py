"""Embeddings for the search index and its queries: one provider, two modes.

- ``FixtureProvider`` (replay): reads one fixture file and never opens a
  connection. A text with no entry is an error, so a replay can only use the
  vectors that were committed.
- ``LiveProvider`` (live): OpenAI ``text-embedding-3-small``, 1536 dimensions,
  over HTTPS. The API key is passed in; this module never reads it.

Indexing and search must use the same provider: the publication records its
``provider_id`` and the search statement matches it. ``ProviderSpec`` is what
both are built from: the pipeline in the agent's process, ``search_tools`` in
its own process from the env the spec writes.

Fixture file (JSON)::

    {"source": "synthetic" | "recorded", "model": "text-embedding-3-small",
     "dimensions": 1536,
     "entries": [{"sha256": <hex of the UTF-8 text>, "text": ..., "vector": ...}]}

An entry's key is ``(model, dimensions, sha256)``; ``text`` must hash to
``sha256``. ``recorded`` entries carry ``vector``: base64 of 1536 little-endian
float32 values, as recorded from the live model. ``synthetic`` entries carry
none: the vector is derived from the text's SHA-256 (a deterministic unit
vector), which exercises the index structure and says nothing about semantic
search quality.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import httpx

from preflight.paths import REPO

MODEL = "text-embedding-3-small"
DIMENSIONS = 1536
OPENAI_URL = "https://api.openai.com/v1/embeddings"
SOURCES = ("synthetic", "recorded")
_SYNTHETIC_TAG = b"preflight-synthetic-embedding-v1"
FIXTURE_FILE = REPO / "fixtures" / "embeddings.json"
MODES = ("fixture", "live")
MODE_ENV = "PREFLIGHT_EMBEDDINGS"
FIXTURE_ENV = "PREFLIGHT_EMBEDDINGS_FIXTURE"
KEY_ENV = "OPENAI_API_KEY"


class EmbeddingError(RuntimeError):
    pass


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def synthetic_vector(text: str) -> list[float]:
    """A unit vector from the text's SHA-256 alone; the same text always gives the same one."""
    stream = hashlib.shake_256(_SYNTHETIC_TAG + bytes.fromhex(text_sha256(text)))
    raw = struct.unpack(f"<{DIMENSIONS}I", stream.digest(4 * DIMENSIONS))
    values = [x / 2**31 - 1.0 for x in raw]
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]


def _checked(vector, label: str) -> list[float]:
    if not isinstance(vector, list) or len(vector) != DIMENSIONS:
        n = len(vector) if isinstance(vector, list) else type(vector).__name__
        raise EmbeddingError(f"{label}: expected {DIMENSIONS} values, got {n}")
    if not all(
        isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) for v in vector
    ):
        raise EmbeddingError(f"{label}: every value must be a finite number")
    return [float(v) for v in vector]


def decode_vector(encoded: str) -> list[float]:
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise EmbeddingError("fixture vector is not base64") from exc
    if len(raw) != 4 * DIMENSIONS:
        raise EmbeddingError(f"fixture vector has {len(raw)} bytes, expected {4 * DIMENSIONS}")
    return list(struct.unpack(f"<{DIMENSIONS}f", raw))


class FixtureProvider:
    def __init__(self, path: Path):
        data = path.read_bytes()
        self.provider_id = f"fixture:{hashlib.sha256(data).hexdigest()}"
        try:
            doc = json.loads(data)
        except ValueError as exc:
            raise EmbeddingError(f"{path.name} is not JSON") from exc
        if not isinstance(doc, dict) or set(doc) != {"source", "model", "dimensions", "entries"}:
            raise EmbeddingError(f"{path.name}: expected source, model, dimensions, entries")
        if doc["source"] not in SOURCES:
            raise EmbeddingError(f"{path.name}: source must be one of {SOURCES}")
        if doc["model"] != MODEL or doc["dimensions"] != DIMENSIONS:
            raise EmbeddingError(
                f"{path.name}: fixture is not {MODEL} with {DIMENSIONS} dimensions"
            )
        if not isinstance(doc["entries"], list):
            raise EmbeddingError(f"{path.name}: entries must be a list")
        self.source = doc["source"]
        keys = {"sha256", "text"} | ({"vector"} if self.source == "recorded" else set())
        self._vectors: dict[str, list[float]] = {}
        for i, entry in enumerate(doc["entries"]):
            if not isinstance(entry, dict) or set(entry) != keys:
                raise EmbeddingError(f"{path.name}: entry {i} must have exactly {sorted(keys)}")
            if not isinstance(entry["text"], str) or text_sha256(entry["text"]) != entry["sha256"]:
                raise EmbeddingError(f"{path.name}: entry {i} text does not match its sha256")
            if entry["sha256"] in self._vectors:
                raise EmbeddingError(f"{path.name}: entry {i} repeats an earlier text")
            vector = (
                decode_vector(entry["vector"])
                if self.source == "recorded"
                else synthetic_vector(entry["text"])
            )
            self._vectors[entry["sha256"]] = _checked(vector, f"{path.name} entry {i}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            digest = text_sha256(text)
            if digest not in self._vectors:
                raise EmbeddingError(f"no fixture entry for input sha256 {digest}")
            out.append(self._vectors[digest])
        return out


class LiveProvider:
    provider_id = f"live:{MODEL}:{DIMENSIONS}"

    def __init__(self, api_key: str, client: httpx.Client | None = None):
        if not isinstance(api_key, str) or not api_key:
            raise EmbeddingError("an OpenAI API key is required for live embeddings")
        self._key = api_key
        self._client = client or httpx.Client(timeout=30)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            res = self._client.post(
                OPENAI_URL,
                headers={"Authorization": f"Bearer {self._key}"},
                json={"model": MODEL, "input": texts, "encoding_format": "float"},
            )
        except httpx.HTTPError as exc:
            raise EmbeddingError(
                f"OpenAI embeddings request failed: {type(exc).__name__}"
            ) from None
        if res.status_code != 200:
            raise EmbeddingError(f"OpenAI embeddings returned HTTP {res.status_code}")
        try:
            rows = res.json()["data"]
            by_index = {row["index"]: row["embedding"] for row in rows}
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingError("OpenAI embeddings response has an unexpected shape") from exc
        if len(rows) != len(texts) or sorted(by_index) != list(range(len(texts))):
            raise EmbeddingError(f"expected {len(texts)} embeddings, one per input")
        return [_checked(by_index[i], f"OpenAI embedding {i}") for i in range(len(texts))]


@dataclass(frozen=True)
class ProviderSpec:
    """Which provider to build: ``fixture`` (from one file, never connects) or ``live``.

    A replay always uses ``fixture``; ``live`` is chosen only by a live run. The
    API key is never part of the spec: ``build`` takes it, and only the live
    mode accepts one.
    """

    mode: str = "fixture"
    fixture: Path = FIXTURE_FILE

    def __post_init__(self):
        if self.mode not in MODES:
            raise EmbeddingError(f"embedding mode must be one of {MODES}, got {self.mode!r}")

    def build(self, api_key: str | None = None):
        if self.mode == "fixture":
            if api_key is not None:
                raise EmbeddingError("the fixture provider takes no API key")
            return FixtureProvider(self.fixture)
        return LiveProvider(api_key)

    def env(self) -> dict[str, str]:
        """The env ``from_env`` reads back (no key). The fixture path is made absolute,
        since the server's working directory need not be this process's."""
        if self.mode == "fixture":
            return {MODE_ENV: "fixture", FIXTURE_ENV: str(self.fixture.resolve())}
        return {MODE_ENV: "live"}

    @classmethod
    def from_env(cls, env: dict[str, str]) -> ProviderSpec:
        mode = env.get(MODE_ENV)
        if mode == "fixture":
            if not env.get(FIXTURE_ENV):
                raise EmbeddingError(f"{FIXTURE_ENV} is required in fixture mode")
            return cls("fixture", Path(env[FIXTURE_ENV]))
        if mode == "live":
            return cls("live")
        raise EmbeddingError(f"{MODE_ENV} must be one of {MODES}")
