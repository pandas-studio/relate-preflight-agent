"""scripts/record-embeddings: the text set, the recorded document, the write, and the key handling.

No test here connects: the live provider is given a mock transport.
"""

from __future__ import annotations

import json
import struct

import httpx
import pytest

from fixtures.server import TOOLS
from preflight import record_embeddings as rec
from preflight.embeddings import (
    DIMENSIONS,
    MODEL,
    EmbeddingError,
    FixtureProvider,
    LiveProvider,
    decode_vector,
    text_sha256,
)


def _vector(i: int) -> list[float]:
    v = [0.0] * DIMENSIONS
    v[i % DIMENSIONS] = 1.0
    v[(i + 1) % DIMENSIONS] = 0.1  # not exactly representable in float32
    return v


class Fake:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return [_vector(i) for i in range(len(texts))]


def test_fixture_texts_are_unique_sorted_and_cover_every_source():
    texts = rec.fixture_texts()
    assert texts == sorted(set(texts))
    assert {t.description for t in TOOLS.values()} <= set(texts)
    assert set(rec.replay_queries()) <= set(texts)
    assert "stale files" in texts and "show disk usage under a scope" in texts
    # recall translations and the replay's translation arguments are embedded too
    assert "범위 아래 디스크 사용량을 보여 줘" in texts
    assert "data 아래 오래된 임시 파일을 정리해 줘" in texts


def test_replay_queries_reads_every_search_tools_call(tmp_path):
    (tmp_path / "a.yaml").write_text(
        "threads:\n"
        "  - id: t\n"
        "    steps:\n"
        "      - ai: {id: a, content: x, tool_calls: [{id: c, name: search_tools,"
        " args: {query: q1}}]}\n"
        "      - task: next\n"
        "        ai: {id: b, content: y, tool_calls: [{id: d, name: purge, args: {}}]}\n"
        "      - expect: []\n"
        "        ai: {id: e, content: z, tool_calls: [{id: f, name: search_tools,"
        " args: {query: q2, translation: t2}}]}\n",
        encoding="utf-8",
    )
    assert rec.replay_queries(tmp_path) == ["q1", "q2", "t2"]


def test_replay_queries_walks_subdirectories_and_both_yaml_suffixes(tmp_path):
    def replay(query):
        return (
            "threads:\n  - id: t\n    steps:\n"
            "      - ai: {id: a, content: x, tool_calls: [{id: c, name: search_tools,"
            f" args: {{query: {query}}}}}]}}\n"
        )

    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "b.yml").write_text(replay("deep"), encoding="utf-8")
    (tmp_path / "a.yaml").write_text(replay("top"), encoding="utf-8")
    (tmp_path / "notes.txt").write_text(replay("ignored"), encoding="utf-8")
    assert rec.replay_queries(tmp_path) == ["top", "deep"]


def test_every_embedded_test_query_is_declared():
    """The queries tests embed by name come from search.yaml, so recording covers them."""
    cases = rec._load(rec.SEARCH_CASES)
    assert set(cases["embedded"].values()) <= set(rec.fixture_texts())


def test_recorded_doc_embeds_once_and_round_trips_as_float32(tmp_path):
    fake = Fake()
    doc = rec.recorded_doc(["b", "a"], fake)
    assert fake.calls == [["b", "a"]]
    assert doc["source"] == "recorded" and doc["model"] == MODEL
    assert doc["dimensions"] == DIMENSIONS
    assert [e["text"] for e in doc["entries"]] == ["b", "a"]
    assert [e["sha256"] for e in doc["entries"]] == [text_sha256("b"), text_sha256("a")]
    f32 = struct.unpack("<f", struct.pack("<f", 0.1))[0]
    assert decode_vector(doc["entries"][0]["vector"])[:2] == [1.0, f32]
    path = tmp_path / "e.json"
    rec.write_fixture(doc, path)
    assert FixtureProvider(path).embed(["a"]) == [decode_vector(doc["entries"][1]["vector"])]


@pytest.mark.parametrize("texts", [[], ["a", "a"]])
def test_recorded_doc_refuses_empty_or_repeated_texts(texts):
    with pytest.raises(EmbeddingError, match="non-empty and unique"):
        rec.recorded_doc(texts, Fake())


def test_a_short_answer_writes_nothing(tmp_path):
    class Short(Fake):
        def embed(self, texts):
            return super().embed(texts)[:-1]

    with pytest.raises(EmbeddingError, match="expected 2 embeddings, got 1"):
        rec.recorded_doc(["a", "b"], Short())


def test_write_fixture_keeps_the_old_file_when_the_new_one_does_not_load(tmp_path):
    path = tmp_path / "e.json"
    good = rec.recorded_doc(["a"], Fake())
    rec.write_fixture(good, path)
    before = path.read_bytes()
    bad = dict(good, entries=[dict(good["entries"][0], sha256="0" * 64)])
    with pytest.raises(EmbeddingError, match="does not match its sha256"):
        rec.write_fixture(bad, path)
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["e.json"]


def test_live_recording_sends_one_request_with_every_text(tmp_path):
    sent = []

    def handler(request):
        body = json.loads(request.content)
        sent.append(body)
        data = [{"index": i, "embedding": _vector(i)} for i in range(len(body["input"]))]
        return httpx.Response(200, json={"data": data})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    texts = rec.fixture_texts()
    doc = rec.recorded_doc(texts, LiveProvider("k" * 24, client=client))
    assert len(sent) == 1 and sent[0]["input"] == texts and sent[0]["model"] == MODEL
    path = tmp_path / "e.json"
    rec.write_fixture(doc, path)
    assert rec.coverage(path) == ([], [])


def test_coverage_names_missing_and_extra_texts(tmp_path):
    path = tmp_path / "e.json"
    texts = rec.fixture_texts()
    rec.write_fixture(rec.recorded_doc([*texts[1:], "nobody embeds this"], Fake()), path)
    assert rec.coverage(path) == ([texts[0]], ["nobody embeds this"])


def test_no_key_records_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(rec, "read_key", lambda name: None)
    monkeypatch.setattr(rec, "write_fixture", lambda *a, **k: pytest.fail("wrote a fixture"))
    with pytest.raises(SystemExit, match="OPENAI_API_KEY is not in .env; nothing was recorded"):
        rec.main([])


def test_check_passes_on_the_committed_fixture(capsys):
    with pytest.raises(SystemExit) as exc:
        rec.main(["--check"])
    assert exc.value.code == 0 and capsys.readouterr().out == ""


def test_unknown_arguments_are_refused():
    with pytest.raises(SystemExit, match="usage"):
        rec.main(["--force"])
