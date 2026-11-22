"""kiwi tokens, the model manifest, the embedding providers, and search's own checks (no Relate)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import socket
import struct
import time
from pathlib import Path

import httpx
import pytest
from mcp.shared.exceptions import McpError
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import ErrorData

from fixtures.server import TOOLS
from preflight import embeddings, tokens
from preflight.embeddings import (
    DIMENSIONS,
    EmbeddingError,
    FixtureProvider,
    LiveProvider,
    ProviderSpec,
    synthetic_vector,
    text_sha256,
)
from preflight.paths import CHILD_ENV, OS_ENV_KEYS, REPO
from preflight.record_embeddings import coverage, fixture_texts
from preflight.search_index import (
    _EXPECTED_INDEXES,
    SEARCH,
    SEARCH_TRANSLATED,
    Publication,
    SearchIndexError,
    SearchRequestError,
    build_docs,
    ensure_indexes,
    search,
    search_fp,
    wait_visible,
)
from preflight.search_server import (
    READER_PASSWORD_ENV,
    READER_URL_ENV,
    build_server,
    search_connection,
)

FIXTURE = REPO / "fixtures" / "embeddings.json"


@pytest.fixture(scope="module")
def tok():
    return tokens.Tokenizer()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "범위 아래 파일들이 차지하는 디스크 사용량을 보여 준다.",
            "범위 아래 파일 차지 디스크 사용량 보이",
        ),
        ("사용량을 보여 줘", "사용량 보이"),
        ("data 아래 디스크 사용량 보여 줘", "data 아래 디스크 사용량 보이"),
        ("백업 파일 지워서 공간 좀 확보해 줘", "백업 파일 지우 공간 확보"),
        # English: one foreign-word token per word, edge punctuation stripped, lowercased,
        # Lucene's English stop words dropped ("under" is not one of them)
        (
            "List the stale files under a scope, by resource ID.",
            "list stale files under scope resource id",
        ),
        ("stale files", "stale files"),
        ("Clean up the stale temp files under data.", "clean up stale temp files under data"),
        ("stale AND backup", "stale backup"),
        ("the a an by", ""),
        ('"quoted" (paren) ID.', "quoted paren id"),
        # letters outside ASCII are letters: only non-alphanumeric edges go
        ("café résumé über", "café résumé über"),
        ("Café.", "café"),
        # resource IDs split at the hyphen, as before the cleaning
        ("data-tmp", "data tmp"),
        ("tmp-1", "tmp 1"),
        # kiwi cuts "backups." in two (ba + ckups., or back + ups.): touching pieces are one word
        ("Delete the backups.", "delete backups"),
        ("backups.", "backups"),
        ("백업backups.파일", "백업 backups 파일"),
        (
            "😀백업backups.파일",
            "백업 backups 파일",
        ),  # an astral-plane prefix: offsets are code points
        ("backups. backups.", "backups backups"),
        ("backups.\tbackups.", "backups backups"),
        ("backups.\nfiles", "backups files"),
        # a number or hanja between two Latin runs keeps them apart
        ("abc123def", "abc 123 def"),
        ("abc漢字def", "abc 漢字 def"),
        # words kiwi does not cut are as before the join
        ("foo.bar", "foo.bar"),
        ("e-mail", "e mail"),
        ("U.S.A.", "u.s.a"),
        ("v2.0", "v 2.0"),
        ("camelCase", "camelcase"),
        ("Remove backups, then files.", "remove backups files"),
        # mixed Korean and English: the Korean path is unchanged, the English word is cleaned
        ("오래된 file을 Delete 해 줘.", "file delete 하"),
        ("data 아래 오래된 임시 파일을 정리해 줘", "data 아래 임시 파일 정리"),
        # irregular and regular conjugation carry a tag suffix (VV-I, VA-I, VV-R)
        ("돕다", "돕"),
        ("어려운 파일", "어렵 파일"),
        ("추워서 파일을 지웠다", "춥 파일 지우"),
        ("", ""),
        ("   ", ""),
        ("!!! ...", ""),
    ],
)
def test_tokens(tok, text, expected):
    assert tok.tokens(text) == expected


def test_every_fixture_description_has_tokens(tok):
    assert all(tok.tokens(t.description) for t in TOOLS.values())


def test_fixture_description_tokens_by_value(tok):
    """All five: four English descriptions cleaned, the Korean one as before the cleaning."""
    assert {key: tok.tokens(t.description) for key, t in TOOLS.items()} == {
        "list_stale": "list stale files under scope resource id",
        "disk_usage": "범위 아래 파일 차지 디스크 사용량 보이",
        "archive": "move one stale files archive instead deleting",
        "purge": "permanently delete all stale files under scope",
        "purge_backups": "permanently delete all backup files free space",
    }


class _Tok:
    def __init__(self, form, tag, start, length=None):
        self.form, self.tag, self.start = form, tag, start
        self.len = len(form) if length is None else length


def test_content_forms_joins_a_run_of_touching_foreign_words():
    """kiwi's token shape, written by hand: every touching SL run becomes the text it covers."""
    text = "abcdef gh.ij 파일"
    toks = [
        _Tok("ab", "SL", 0),
        _Tok("cd", "SL", 2),
        _Tok("ef", "SL", 4),  # three pieces in a row: one word
        _Tok("gh", "SL", 7),  # one space after "ef": a new word
        _Tok(".", "SF", 9),  # another tag between two SL tokens: not joined
        _Tok("ij", "SL", 10),
        _Tok("파일", "NNG", 13),
    ]
    assert tokens.content_forms(text, toks) == ["abcdef", "gh", "ij", "파일"]
    # another token between two SL tokens whose offsets touch: still not joined
    # (a join that filtered other tags out first would give "abcd")
    barrier = [_Tok("ab", "SL", 0), _Tok("x", "SO", 2, 0), _Tok("cd", "SL", 2)]
    assert tokens.content_forms("abcd", barrier) == ["ab", "cd"]
    # offsets out of order or overlapping: not touching, so separate words
    assert tokens.content_forms("abcd", [_Tok("cd", "SL", 2), _Tok("ab", "SL", 0)]) == [
        "cd",
        "ab",
    ]
    assert tokens.content_forms("abcd", [_Tok("abc", "SL", 0), _Tok("cd", "SL", 2)]) == [
        "abc",
        "cd",
    ]
    # a joined run that is a stop word, or only punctuation, leaves nothing
    assert tokens.content_forms("the", [_Tok("th", "SL", 0), _Tok("e", "SL", 2)]) == []
    assert tokens.content_forms("..", [_Tok(".", "SL", 0), _Tok(".", "SL", 1)]) == []


def test_stop_words_are_lucenes_33():
    assert len(tokens.ENGLISH_STOP_WORDS) == 33
    assert {"the", "a", "and", "with", "will"} <= tokens.ENGLISH_STOP_WORDS
    assert "under" not in tokens.ENGLISH_STOP_WORDS


def test_installed_model_matches_the_manifest():
    tokens.check_model(tokens.model_dir())


def _fake_model(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    for name in ("a.mdl", "b.dict"):
        (root / name).write_bytes(name.encode())
    (root / "__init__.py").write_text("")
    manifest = {n: hashlib.sha256(n.encode()).hexdigest() for n in ("a.mdl", "b.dict")}
    return root, manifest


def test_model_check_refuses_a_changed_missing_or_extra_file(tmp_path):
    root, manifest = _fake_model(tmp_path)
    tokens.check_model(root, manifest)
    (root / "a.mdl").write_bytes(b"other")
    with pytest.raises(tokens.TokenizerError, match="a.mdl is not the pinned one"):
        tokens.check_model(root, manifest)
    (root / "a.mdl").unlink()
    with pytest.raises(tokens.TokenizerError, match=r"missing \['a.mdl'\]"):
        tokens.check_model(root, manifest)
    (root / "a.mdl").write_bytes(b"a.mdl")
    (root / "c.mdl").write_bytes(b"c")
    with pytest.raises(tokens.TokenizerError, match=r"extra \['c.mdl'\]"):
        tokens.check_model(root, manifest)


def test_model_check_refuses_a_symlinked_file(tmp_path):
    root, manifest = _fake_model(tmp_path)
    real = tmp_path / "real"
    real.write_bytes(b"a.mdl")
    (root / "a.mdl").unlink()
    (root / "a.mdl").symlink_to(real)
    with pytest.raises(tokens.TokenizerError, match="a.mdl is not the pinned one"):
        tokens.check_model(root, manifest)


def test_tokenizer_refuses_a_model_that_fails_the_manifest(tmp_path):
    root, _ = _fake_model(tmp_path)
    with pytest.raises(tokens.TokenizerError, match="kiwi model files differ"):
        tokens.Tokenizer(root)


# ---------------------------------------------------------------- embeddings


def test_synthetic_vectors_are_deterministic_unit_vectors():
    a, b = synthetic_vector("stale files"), synthetic_vector("stale files")
    assert a == b and len(a) == DIMENSIONS
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0, rel_tol=1e-9)
    assert synthetic_vector("stale file") != a


def test_repo_fixture_is_recorded_and_holds_exactly_the_texts_embedded():
    p = FixtureProvider(FIXTURE)
    assert p.source == "recorded"
    assert p.provider_id == "fixture:" + hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    assert coverage(FIXTURE) == ([], [])
    assert {t.description for t in TOOLS.values()} <= set(fixture_texts())


def test_fixture_provider_never_connects(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the fixture provider opened a connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    p = FixtureProvider(FIXTURE)
    assert len(p.embed([t.description for t in TOOLS.values()])) == len(TOOLS)
    with pytest.raises(EmbeddingError, match="no fixture entry for input sha256"):
        p.embed(["a text nobody recorded"])


def _write(tmp_path, doc) -> object:
    path = tmp_path / "e.json"
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def _doc(source="synthetic", entries=None):
    entries = entries if entries is not None else [{"sha256": text_sha256("x"), "text": "x"}]
    return {
        "source": source,
        "model": embeddings.MODEL,
        "dimensions": DIMENSIONS,
        "entries": entries,
    }


def _b64(values) -> str:
    return base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(source="guessed"), "source must be one of"),
        (lambda d: d.update(model="text-embedding-3-large"), "is not text-embedding-3-small"),
        (lambda d: d.update(dimensions=512), "with 1536 dimensions"),
        (lambda d: d.pop("entries"), "expected source, model, dimensions, entries"),
        (lambda d: d.update(entries={}), "entries must be a list"),
        (lambda d: d.update(entries=None), "entries must be a list"),
        (lambda d: d["entries"][0].update(text="y"), "does not match its sha256"),
        (lambda d: d["entries"].append(dict(d["entries"][0])), "repeats an earlier text"),
        (lambda d: d["entries"][0].update(vector=_b64([0.0] * DIMENSIONS)), "must have exactly"),
    ],
)
def test_malformed_synthetic_fixtures_are_refused(tmp_path, change, message):
    doc = _doc()
    change(doc)
    with pytest.raises(EmbeddingError, match=message):
        FixtureProvider(_write(tmp_path, doc))


def test_recorded_fixture_round_trip_and_length_check(tmp_path):
    values = [0.0] * DIMENSIONS
    values[3] = 0.5
    good = [{"sha256": text_sha256("x"), "text": "x", "vector": _b64(values)}]
    p = FixtureProvider(_write(tmp_path, _doc("recorded", good)))
    assert p.source == "recorded" and p.embed(["x"]) == [values]
    short = [{"sha256": text_sha256("x"), "text": "x", "vector": _b64(values[:-1])}]
    with pytest.raises(EmbeddingError, match="6140 bytes, expected 6144"):
        FixtureProvider(_write(tmp_path, _doc("recorded", short)))
    nan = list(values)
    nan[0] = float("nan")
    bad = [{"sha256": text_sha256("x"), "text": "x", "vector": _b64(nan)}]
    with pytest.raises(EmbeddingError, match="finite number"):
        FixtureProvider(_write(tmp_path, _doc("recorded", bad)))
    missing = [{"sha256": text_sha256("x"), "text": "x"}]
    with pytest.raises(EmbeddingError, match="must have exactly"):
        FixtureProvider(_write(tmp_path, _doc("recorded", missing)))


KEY = "sk-test-NOT-A-REAL-KEY-0123456789"


def _live(handler) -> LiveProvider:
    return LiveProvider(KEY, client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_live_provider_request_and_reordered_response():
    seen = []

    def handler(request):
        seen.append((request.url, request.headers["authorization"], json.loads(request.content)))
        rows = [
            {"index": 1, "embedding": [0.0, 1.0] + [0.0] * (DIMENSIONS - 2)},
            {"index": 0, "embedding": [1.0] + [0.0] * (DIMENSIONS - 1)},
        ]
        return httpx.Response(200, json={"data": rows, "model": embeddings.MODEL})

    got = _live(handler).embed(["a", "b"])
    assert seen == [
        (
            httpx.URL(embeddings.OPENAI_URL),
            f"Bearer {KEY}",
            {"model": embeddings.MODEL, "input": ["a", "b"], "encoding_format": "float"},
        )
    ]
    assert [v[:2] for v in got] == [[1.0, 0.0], [0.0, 1.0]]
    assert LiveProvider.provider_id == "live:text-embedding-3-small:1536"


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(401, json={"error": {"message": f"bad key {KEY}"}}), "HTTP 401"),
        (httpx.Response(200, json={"data": []}), "expected 1 embeddings"),
        (httpx.Response(200, json={"nope": 1}), "unexpected shape"),
        (httpx.Response(200, text="not json"), "unexpected shape"),
        (
            httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0] * 8}]}),
            "expected 1536 values, got 8",
        ),
    ],
)
def test_live_provider_refusals_never_echo_the_key(response, message):
    with pytest.raises(EmbeddingError, match=message) as exc:
        _live(lambda request: response).embed(["a"])
    assert KEY not in str(exc.value) and "NOT-A-REAL" not in repr(exc.value)


def test_live_provider_network_error_never_echoes_the_key():
    def handler(request):
        raise httpx.ConnectError(f"cannot reach, key {KEY}")

    with pytest.raises(EmbeddingError, match="request failed: ConnectError") as exc:
        _live(handler).embed(["a"])
    assert KEY not in str(exc.value) and exc.value.__cause__ is None


# ---------------------------------------------------------------- documents


class Stub:
    provider_id = "fixture:stub"

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return [synthetic_vector(t) for t in texts]


def test_build_docs_orders_by_key_and_records_what_they_came_from(tok):
    stub = Stub()
    docs = build_docs([("b::x", "stale files"), ("a::y", "사용량을 보여 줘")], tok, stub)
    assert [(d["key"], d["tokens"]) for d in docs] == [
        ("a::y", "사용량 보이"),
        ("b::x", "stale files"),
    ]
    assert stub.calls == [["사용량을 보여 줘", "stale files"]]
    assert docs[0]["emb"] == synthetic_vector("사용량을 보여 줘")
    assert docs[0]["search_fp"] == search_fp("사용량을 보여 줘", "fixture:stub", tok.policy)
    assert tok.policy == tokens.TOKEN_POLICY
    assert search_fp("x", "fixture:a") != search_fp("x", "fixture:b")
    # the same description and provider under another token policy: another fingerprint
    assert search_fp("x", "fixture:a", "kiwi-content-v0") != search_fp("x", "fixture:a")
    assert search_fp("x", "fixture:a", "kiwi-content+sl-clean-v1") != search_fp("x", "fixture:a")


@pytest.mark.parametrize(
    ("tools", "message"),
    [
        ([], "no exposed tools"),
        ([("a::x", "one"), ("a::x", "two")], r"repeat: \['a::x'\]"),
        ([("a::x", None)], "a::x has no description"),
        ([("a::x", "   ")], "a::x has no description"),
        ([("a::x", "!!!")], "no searchable tokens"),
        ([("", "stale")], "a tool has no key"),
    ],
)
def test_build_docs_refusals(tok, tools, message):
    stub = Stub()
    with pytest.raises(SearchIndexError, match=message):
        build_docs(tools, tok, stub)
    assert stub.calls == []  # refused before anything is embedded


def test_indexing_fails_offline_when_the_fixture_lacks_a_tool_description(
    tok, tmp_path, monkeypatch
):
    """The committed fixture minus one description: the index is refused, nothing connects."""
    doc = json.loads(FIXTURE.read_bytes())
    dropped = TOOLS["purge"].description
    doc["entries"] = [e for e in doc["entries"] if e["text"] != dropped]
    path = tmp_path / "e.json"
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    def refuse(*args, **kwargs):
        raise AssertionError("indexing opened a connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    tools = sorted((t.key, t.description) for t in TOOLS.values())
    assert len(build_docs(tools, tok, FixtureProvider(FIXTURE))) == len(TOOLS)
    with pytest.raises(
        EmbeddingError, match=f"no fixture entry for input sha256 {text_sha256(dropped)}"
    ):
        build_docs(tools, tok, FixtureProvider(path))


# ---------------------------------------------------------------- barrier, with a stub reader


class _Text:
    def __init__(self, text):
        self.text = text


class _Result:
    def __init__(self, body):
        self.content, self.isError = [_Text(json.dumps(body))], False


class StubReader:
    """Answers the barrier's reads as a reader showing ``pub`` would, after ``delay`` s."""

    def __init__(self, pub, delay=0.0, stall=False):
        self.pub, self.delay, self.stall, self.calls = pub, delay, stall, 0

    async def call_tool(self, name, args):
        self.calls += 1
        if self.stall:
            await asyncio.Event().wait()
        await asyncio.sleep(self.delay)
        rows = [{"pid": self.pub.publish_id, "key": k} for k in self.pub.keys]
        return _Result({"rows": rows, "error": None})


PUB = Publication("p" * 32, "fixture:stub", ("a::x", "b::y"))


def test_barrier_passes_on_a_reader_showing_the_publication():
    reader = StubReader(PUB)
    asyncio.run(wait_visible(reader, PUB, timeout=1))
    assert reader.calls == 2  # vector, full-text


@pytest.mark.parametrize("reader", [StubReader(PUB, delay=0.2), StubReader(PUB, stall=True)])
def test_barrier_deadline_bounds_a_slow_or_stalled_reader(reader):
    async def run():  # the outer limit turns a barrier that ignores its deadline into a failure
        await asyncio.wait_for(wait_visible(reader, PUB, timeout=0.1), 2)

    started = time.monotonic()
    with pytest.raises(SearchIndexError, match="within 0.1 s"):
        asyncio.run(run())
    assert time.monotonic() - started < 0.5


def test_index_definitions_must_be_node_indexes():
    class Session:
        def __init__(self, entity):
            self.entity = entity

        def run(self, statement, **params):
            if not statement.startswith("SHOW INDEXES"):
                return Done()
            return [
                {
                    "name": name,
                    "type": kind,
                    "entityType": self.entity,
                    "labelsOrTypes": labels,
                    "properties": props,
                    "options": {"indexConfig": config},
                }
                for name, (kind, labels, props, config) in sorted(_EXPECTED_INDEXES.items())
            ]

    class Done:
        def consume(self):
            return None

    ensure_indexes(Session("NODE"))
    with pytest.raises(SearchIndexError, match="is not the expected definition"):
        ensure_indexes(Session("RELATIONSHIP"))


# ---------------------------------------------------------------- provider spec, server env


def test_provider_spec_round_trips_through_the_server_env(tmp_path):
    fixture = ProviderSpec("fixture", tmp_path / "e.json")
    assert ProviderSpec.from_env(fixture.env()) == fixture
    assert ProviderSpec.from_env(ProviderSpec("live").env()) == ProviderSpec("live")
    relative = ProviderSpec("fixture", Path("fixtures/embeddings.json"))
    assert Path(relative.env()["PREFLIGHT_EMBEDDINGS_FIXTURE"]).is_absolute()
    assert ProviderSpec().fixture == FIXTURE and ProviderSpec().mode == "fixture"
    with pytest.raises(EmbeddingError, match="must be one of"):
        ProviderSpec("openai")
    for env in ({}, {"PREFLIGHT_EMBEDDINGS": "other"}, {"PREFLIGHT_EMBEDDINGS": "fixture"}):
        with pytest.raises(EmbeddingError):
            ProviderSpec.from_env(env)


def test_provider_spec_takes_a_key_in_live_mode_only():
    assert ProviderSpec().build().provider_id == FixtureProvider(FIXTURE).provider_id
    with pytest.raises(EmbeddingError, match="takes no API key"):
        ProviderSpec().build("sk-" + "x" * 30)
    with pytest.raises(EmbeddingError, match="API key is required"):
        ProviderSpec("live").build(None)
    assert ProviderSpec("live").build("sk-" + "x" * 30).provider_id == LiveProvider.provider_id


def test_search_server_env_is_an_allowlist(monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LANGFUSE_SECRET_KEY", "NEO4J_PASSWORD"):
        monkeypatch.setenv(name, "from-the-shell-" + "x" * 20)
    base = {READER_URL_ENV: "http://127.0.0.1:1/mcp", READER_PASSWORD_ENV: "pw"}
    fixture = search_connection(ProviderSpec(), reader_url="http://127.0.0.1:1/mcp", password="pw")
    assert {k: fixture["env"][k] for k in CHILD_ENV} == CHILD_ENV
    extra = set(fixture["env"]) - set(OS_ENV_KEYS) - set(CHILD_ENV)
    assert {k: fixture["env"][k] for k in extra} == base | ProviderSpec().env()
    assert fixture["args"] == ["-I", "-m", "preflight.search_server"]
    live = search_connection(
        ProviderSpec("live"), reader_url="http://127.0.0.1:1/mcp", password="pw", api_key="k" * 24
    )
    assert {k: live["env"][k] for k in CHILD_ENV} == CHILD_ENV
    extra = set(live["env"]) - set(OS_ENV_KEYS) - set(CHILD_ENV)
    want = base | ProviderSpec("live").env() | {"OPENAI_API_KEY": "k" * 24}
    assert {k: live["env"][k] for k in extra} == want
    for spec, key in ((ProviderSpec(), "k" * 24), (ProviderSpec("live"), None)):
        with pytest.raises(EmbeddingError, match="live mode and only then"):
            search_connection(spec, reader_url="u", password="pw", api_key=key)


# ---------------------------------------------------------------- search, with a stub reader


class _Error:
    def __init__(self, text):
        self.content, self.isError = [_Text(text)], True


class SearchReader:
    """Answers the search statement with ``rows`` and the state read with ``states``.

    ``fail``: ``"search"`` or ``"state"`` answers that read with an error result;
    ``raise`` makes every call raise, as ClientSession.call_tool does on an MCP error.
    """

    def __init__(self, rows, states=(), fail=None):
        self.rows, self.states, self.fail, self.statements = rows, list(states), fail, []

    async def call_tool(self, name, args):
        self.statements.append(args["statement"])
        if self.fail == "raise":
            raise McpError(ErrorData(code=-32603, message="reader went away"))
        kind = "search" if "SEARCH d IN" in args["statement"] else "state"
        if self.fail == kind:
            return _Error("boom")
        if "SEARCH d IN" in args["statement"]:
            return _Result({"rows": self.rows, "error": None})
        return _Result({"rows": [{"p": p} for p in self.states], "error": None})


class OneVector:
    provider_id = "fixture:stub"

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts)
        return [[0.0] * DIMENSIONS for _ in texts]


@pytest.mark.parametrize(
    ("query", "k"),
    [("", 5), ("   ", 5), (None, 5), (3, 5), ("q", 0), ("q", 21), ("q", True), ("q", 2.0)],
)
def test_search_refuses_a_bad_request_before_reading(tok, query, k):
    reader, provider = SearchReader([]), OneVector()
    with pytest.raises(SearchRequestError):
        asyncio.run(search(reader, tok, provider, query, k))
    assert reader.statements == [] and provider.calls == []


@pytest.mark.parametrize("translation", ["", "   ", None, 3, ["stale"]])
def test_search_refuses_a_bad_translation_before_reading(tok, translation):
    reader, provider = SearchReader([]), OneVector()
    with pytest.raises(SearchRequestError, match="translation"):
        asyncio.run(search(reader, tok, provider, "stale files", 5, translation))
    assert reader.statements == [] and provider.calls == []


def test_search_with_a_translation_runs_four_sources(tok):
    rows = [{"key": "a::x", "s": 0.5}]
    reader, provider = SearchReader(rows), OneVector()
    got = asyncio.run(
        search(reader, tok, provider, "백업을 지워 줘", 1, "Delete the backup files.")
    )
    assert got == {
        "query": "백업을 지워 줘",
        "tokens": "백업 지우",
        "translation": "Delete the backup files.",
        "translation_tokens": "delete backup files",
        "results": [{"key": "a::x", "score": 0.5}],
    }
    assert provider.calls == [["백업을 지워 줘", "Delete the backup files."]]  # one embedding call
    assert reader.statements == [SEARCH_TRANSLATED]


def test_search_without_a_translation_runs_two_sources(tok):
    reader, provider = SearchReader([{"key": "a::x", "s": 0.5}]), OneVector()
    got = asyncio.run(search(reader, tok, provider, "stale", 1))
    assert set(got) == {"query", "tokens", "results"}
    assert provider.calls == [["stale"]] and reader.statements == [SEARCH]


def test_search_returns_rows_as_candidates(tok):
    rows = [{"key": "a::x", "s": 0.5}, {"key": "b::y", "s": 0.25}]
    got = asyncio.run(search(SearchReader(rows), tok, OneVector(), "Stale files", 2))
    assert got == {
        "query": "Stale files",
        "tokens": "stale files",
        "results": [{"key": "a::x", "score": 0.5}, {"key": "b::y", "score": 0.25}],
    }


@pytest.mark.parametrize(
    ("states", "diagnosis"),
    [
        ([], "the graph has no published search index"),
        (["fixture:other"], "published with provider ['fixture:other'], not fixture:stub"),
        (["fixture:stub"], "the published index matched nothing"),
        (["fixture:a", "fixture:stub"], "published with provider ['fixture:a', 'fixture:stub']"),
    ],
)
def test_search_with_no_row_says_why(tok, states, diagnosis):
    reader = SearchReader([], states)
    got = asyncio.run(search(reader, tok, OneVector(), "stale", 5))
    assert got["results"] == [] and diagnosis in got["diagnosis"]
    assert len(reader.statements) == 2


@pytest.mark.parametrize(
    ("fail", "message"),
    [
        ("search", "search failed: error: boom"),
        ("state", "search failed: error: boom"),  # no row, then the diagnostic read fails
        ("raise", "search failed: McpError: reader went away"),
    ],
)
def test_a_failed_search_read_raises(tok, fail, message):
    with pytest.raises(SearchIndexError, match=message):
        asyncio.run(search(SearchReader([], fail=fail), tok, OneVector(), "stale", 5))


@pytest.mark.parametrize("fail", ["search", "state", "raise"])
def test_the_server_answers_a_failed_read_with_search_failed(tok, fail):
    """Through the registered MCP handler: always isError with {code, detail}."""

    async def run():
        server = build_server(SearchReader([], fail=fail), tok, OneVector())
        async with create_connected_server_and_client_session(server) as client:
            return await client.call_tool("search_tools", {"query": "stale"})

    result = asyncio.run(run())
    body = json.loads(result.content[0].text)
    assert result.isError is True and body["code"] == "SEARCH_FAILED"
    assert set(body) == {"code", "detail"}


def test_the_server_lists_translation_as_an_optional_string(tok):
    async def run():
        server = build_server(SearchReader([]), tok, OneVector())
        async with create_connected_server_and_client_session(server) as client:
            return (await client.list_tools()).tools

    (tool,) = asyncio.run(run())
    schema = tool.inputSchema
    assert schema["properties"]["translation"]["type"] == "string"
    assert schema["required"] == ["query"] and schema["additionalProperties"] is False


@pytest.mark.parametrize("translation", ["", "   ", None, 3])
def test_the_server_refuses_a_bad_translation_before_reading(tok, translation):
    reader, provider = SearchReader([]), OneVector()

    async def run():
        server = build_server(reader, tok, provider)
        async with create_connected_server_and_client_session(server) as client:
            return await client.call_tool(
                "search_tools", {"query": "stale", "translation": translation}
            )

    result = asyncio.run(run())
    assert result.isError is True and json.loads(result.content[0].text)["code"] == "BAD_REQUEST"
    assert reader.statements == [] and provider.calls == []


def test_the_server_answers_like_search_with_a_translation(tok):
    rows = [{"key": "a::x", "s": 0.5}]
    direct = asyncio.run(search(SearchReader(rows), tok, OneVector(), "stale", 1, "오래된"))

    async def run():
        server = build_server(SearchReader(rows), tok, OneVector())
        async with create_connected_server_and_client_session(server) as client:
            return await client.call_tool(
                "search_tools", {"query": "stale", "translation": "오래된", "k": 1}
            )

    result = asyncio.run(run())
    assert result.isError is False and json.loads(result.content[0].text) == direct


def test_the_server_answers_a_search_with_its_body(tok):
    rows = [{"key": "a::x", "s": 0.5}]

    async def run():
        server = build_server(SearchReader(rows), tok, OneVector())
        async with create_connected_server_and_client_session(server) as client:
            return await client.call_tool("search_tools", {"query": "stale", "k": 1})

    result = asyncio.run(run())
    assert result.isError is False
    assert json.loads(result.content[0].text)["results"] == [{"key": "a::x", "score": 0.5}]
