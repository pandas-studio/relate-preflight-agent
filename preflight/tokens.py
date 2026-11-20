"""Korean morpheme tokens for Relate's full-text index, from kiwi.

Relate 1.1.0 indexes whitespace-separated words only (its ``cjk`` analyzer is
the standard one), so "사용량을" never matches "사용량". Descriptions and
queries are both split by kiwi into morphemes, and only content morphemes are
kept: nouns, verb and adjective stems, roots, and foreign words, numbers and
hanja as kiwi tags them. Particles, endings, affixes, auxiliary verbs, adverbs
and punctuation are dropped, since one of them in a query ("을", "어") would
match nearly every document.

English comes out of kiwi as foreign-word (``SL``) tokens, one per word,
with any punctuation glued to a word's edge (``scope.``). kiwi 0.24.1 also
cuts some words with a period after them in two (``backups.`` -> ``ba`` +
``ckups.``, measured), so foreign-word tokens that touch in the text (one ends
where the next starts, with no other token between) are first joined back
into the text they cover. Those tokens alone are then cleaned
(``TOKEN_POLICY``): characters that are neither letters nor digits
(``str.isalnum``, so ``café`` keeps its ``é``) are stripped from both ends, the
rest is lowercased, and Lucene's 33 English stop words are dropped. Korean
morphemes, numbers and hanja are kept as kiwi gives them. Documents and
queries go through the same tokens, and the policy name is part of each
document's ``search_fp``.

The model is pinned twice: the package versions in pyproject.toml and a SHA-256
manifest of the model files, checked every time a tokenizer is built, so a
different model can never produce tokens silently.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

KIWI_VERSION = "0.24.1"
MODEL_VERSION = "0.24.0"

# kiwipiepy_model 0.24.0: every model file, by name (the package's .py files excluded).
MODEL_MANIFEST = {
    "combiningRule.txt": "4f78771daa3dd8a52aa0b5c8824396578ece8e8bbaa11cf3add82721b046bc15",
    "cong.mdl": "5f64105e45f04e5313f41c0ff1db5fe629780c8076c4a6fd3b1b2cf78c2cc934",
    "default.dict": "d4293e44b2588d0c3aabbce607a0f41ad3534abd31b34139847b127254e01549",
    "dialect.dict": "bb6f0ab37dbfcc0fd33dc679121218d24725ae438f31bb362f9b24703e93cda2",
    "extract.mdl": "a0c92ffc051e43ae497845cdb8d4c8b9e2f359893cb55c67279c76d1d531ee17",
    "multi.dict": "e9eff7712d163b214c750333a5d388ab77b50ec386ae55b360babcd24c0c3195",
    "nounchr.mdl": "4b687e36836dd60dcb7addcfcf369ac082b339bab76549574ac1ce2b7ccd6836",
    "sj.morph": "d0af27b3863799cc2058f66c8058cb2bc0d16e8ae0daaf42c7739b4e375523d7",
    "typo.dict": "aa15e48fcd32886441fc1ff9719a3109d3192e91d4b67efbd64260610d68322d",
}

# Kept: common and proper nouns, numerals, verb and adjective stems, roots,
# foreign words, hanja, numbers. Compared on the base tag: kiwi marks irregular
# and regular conjugation with a suffix (돕다 -> 돕/VV-I, 어려운 -> 어렵/VA-I).
CONTENT_TAGS = frozenset({"NNG", "NNP", "NR", "VV", "VA", "XR", "SL", "SH", "SN"})

# The cleaning applied to foreign-word (SL) tokens; bump the version whenever
# tokens() changes what it returns for the same text. v2: touching SL tokens are joined.
TOKEN_POLICY = "kiwi-content+sl-clean-v2"

# Lucene's EnglishAnalyzer.ENGLISH_STOP_WORDS_SET (org.apache.lucene.analysis.en),
# copied as a fixed list: the full-text index uses Relate's standard-no-stop-words
# analyzer, so the tokens themselves leave these words out.
ENGLISH_STOP_WORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their "
    "then there these they this to was will with".split()
)


class TokenizerError(RuntimeError):
    pass


def model_dir() -> Path:
    import kiwipiepy_model

    return Path(kiwipiepy_model.__file__).resolve().parent


def check_model(root: Path, manifest: dict[str, str] = MODEL_MANIFEST) -> None:
    """Every model file present, none extra, each with its pinned SHA-256."""
    found = {p.name for p in root.iterdir() if p.is_file() and p.suffix != ".py"}
    if found != set(manifest):
        missing, extra = sorted(set(manifest) - found), sorted(found - set(manifest))
        raise TokenizerError(f"kiwi model files differ: missing {missing}, extra {extra}")
    for name, digest in manifest.items():
        path = root / name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise TokenizerError(f"kiwi model file {name} is not the pinned one")


def clean_foreign(form: str) -> str:
    """An SL token's form: no non-alphanumeric edge characters, lowercase; "" for a stop word."""
    start, end = 0, len(form)
    while start < end and not form[start].isalnum():
        start += 1
    while end > start and not form[end - 1].isalnum():
        end -= 1
    word = form[start:end].lower()
    return "" if word in ENGLISH_STOP_WORDS else word


def content_forms(text: str, tokens) -> list[str]:
    """Content forms from kiwi tokens (each with ``form``, ``tag``, ``start``, ``len``), in order.

    A run of SL tokens in which each starts where the previous one ends is one
    word: its form is the text it covers. kiwi's offsets are indices into the
    Python string (code points, measured).
    """
    out: list[str] = []
    run_start = run_end = None

    def flush():
        nonlocal run_start
        if run_start is not None:
            word = clean_foreign(text[run_start:run_end])
            if word:
                out.append(word)
        run_start = None

    for t in tokens:
        tag = t.tag.split("-")[0]
        if tag == "SL":
            if run_start is not None and t.start == run_end:
                run_end = t.start + t.len
                continue
            flush()
            run_start, run_end = t.start, t.start + t.len
            continue
        flush()
        if tag in CONTENT_TAGS:
            out.append(t.form)
    flush()
    return out


class Tokenizer:
    """Content-morpheme tokens joined by single spaces."""

    policy = TOKEN_POLICY

    def __init__(self, root: Path | None = None):
        import kiwipiepy
        import kiwipiepy_model

        if kiwipiepy.__version__ != KIWI_VERSION or kiwipiepy_model.__version__ != MODEL_VERSION:
            raise TokenizerError(
                f"kiwipiepy {kiwipiepy.__version__} / model {kiwipiepy_model.__version__}; "
                f"pinned {KIWI_VERSION} / {MODEL_VERSION}"
            )
        root = model_dir() if root is None else root
        check_model(root)
        self._kiwi = kiwipiepy.Kiwi(model_path=str(root))

    def tokens(self, text: str) -> str:
        if not isinstance(text, str):
            raise TokenizerError(f"expected text, got {type(text).__name__}")
        return " ".join(content_forms(text, self._kiwi.tokenize(text)))
