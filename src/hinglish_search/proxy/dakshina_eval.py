"""A spelling-robustness variant of Hinglish-TOP, using spellings people attested.

Each query keeps its id and its answers, but its Hindi words are swapped for other
spellings recorded in Google's Dakshina dataset ("kuch" becomes "kuchh"). Comparing
a model on this set and on the original, query by query, shows what spelling alone
costs it. Queries with nothing to swap are left out, since they would only hide
the effect.

Dakshina Hindi is CC BY-SA 4.0. Eval only: it stays out of training so the model's
Apache-2.0 story stays clean. Its forms come from romanized Wikipedia text, so it
is weak on chat shortening ("nhi") and some swaps look formal ("sakate"). A rule
edited these queries, so ``human-parallel`` overstates them slightly; the
``spelling_variant`` tag marks every one.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path

import httpx

from hinglish_search.corpus.fetch import PoliteClient
from hinglish_search.paths import PROXY_DIR
from hinglish_search.proxy.common import (
    DOCS_NAME,
    HTTP_CACHE_DIR,
    fetch_verified,
    write_query_set,
)
from hinglish_search.proxy.hinglish_top import SOURCE_ID as PARENT_SET
from hinglish_search.schema import Doc, Qrel, Query, read_jsonl
from hinglish_search.testset import QRELS_NAME, QUERIES_NAME
from hinglish_search.text import has_devanagari, phonetic_key, tokenize

TAR_URL = "https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar"
RESPELLED_SET = f"{PARENT_SET}_respelled"

# The tar is 2 GB and dated 2020, so these files are read by position. The checksum
# proves the position still holds the right bytes.
LEXICON_FILES = (  # data offset in the tar, size, sha256
    (322258944, 125512, "62019ba0e046ceffd7211a2797daf2d2970da77586ee056dcecaa34c38392bce"),
    (322385408, 1326377, "4b3f872d3363a91f949dfb640acab6a968ed7d2d65829a22af662c3e99ef7803"),
    (323712512, 128062, "37dccdd2ca18a520267588b472f293ce805a1444a5ca2a99169417da17d9bafd"),
)
ALIGNED_FILE = (
    608018944,
    3523557,
    "f35a1eebc6a9cdf6cb22dc262be122b1be541db8e7de340260e6823a05ac5224",
)

EXPECTED_COUNTS = {"documents": 9546, "queries": 6211, "judgments": 6258}

# Seen once could be a slip. Counts are not frequencies: Dakshina asked annotators
# for forms, so a count only says how many times a spelling was offered.
MIN_ATTESTATIONS = 2

_WORD = re.compile(r"\b[A-Za-z]+\b")

Attestation = tuple[str, str, int]  # Devanagari word, Roman form, times seen


class RangeTransport(httpx.BaseTransport):
    """Send a URL's ``#bytes=a-b`` fragment as a Range header.

    ``PoliteClient`` has no ranges and the tar is 2 GB. Keeping the range in the
    URL gives each range its own cache entry, and passing a 206 off as a 200 lets
    the client cache it as usual. A server that ignores the range would send the
    whole tar, so that stops the fetch.
    """

    def __init__(self, inner: httpx.BaseTransport) -> None:
        self._inner = inner

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        wanted = request.url.fragment
        if not wanted.startswith("bytes="):
            return self._inner.handle_request(request)
        request.headers["Range"] = wanted
        response = self._inner.handle_request(request)
        if response.status_code == 200:
            response.close()
            raise ValueError(f"{request.url}: the server ignored the Range header")
        if response.status_code == 206:
            response.status_code = 200
        return response


def range_client() -> PoliteClient:
    return PoliteClient(cache_dir=HTTP_CACHE_DIR, transport=RangeTransport(httpx.HTTPTransport()))


def _fetch_member(client: PoliteClient, member: tuple[int, int, str]) -> str:
    offset, size, sha256 = member
    url = f"{TAR_URL}#bytes={offset}-{offset + size - 1}"
    return fetch_verified(client, url, sha256).content.decode("utf-8")


def parse_lexicon(text: str) -> list[Attestation]:
    """Read a lexicon file: Devanagari word, Roman form, attestation count."""
    attestations: list[Attestation] = []
    for line in text.splitlines():
        native, roman, count = line.split("\t")
        attestations.append((native, roman, int(count)))
    return attestations


def parse_aligned(text: str) -> list[Attestation]:
    """Read aligned sentences: one token pair per line, sentences end in ``</s>``."""
    counts: Counter[tuple[str, str]] = Counter()
    for line in text.splitlines():
        native, roman = line.split("\t")
        if has_devanagari(native):
            counts[(native, roman)] += 1
    return [(native, roman, count) for (native, roman), count in counts.items()]


def fetch_attestations(client: PoliteClient) -> list[Attestation]:
    attestations: list[Attestation] = []
    for member in LEXICON_FILES:
        attestations.extend(parse_lexicon(_fetch_member(client, member)))
    attestations.extend(parse_aligned(_fetch_member(client, ALIGNED_FILE)))
    return attestations


def _one_letter_apart(first: str, second: str) -> bool:
    """True if one added, dropped or changed letter turns one word into the other."""
    short, long = sorted((first, second), key=len)
    if len(long) - len(short) > 1:
        return False
    for index, letter in enumerate(short):
        if letter != long[index]:
            return short[index + 1 :] == long[index + 1 :] or short[index:] == long[index + 1 :]
    return True


def _is_variant(form: str, other: str) -> bool:
    """True if ``other`` is a spelling of ``form``, not another word or a slip.

    Dakshina's readings come from Wikipedia text, so a Hinglish "kardo" (kar do) can
    land on करोड़ through a typed "karod". One letter of distance rules that out.
    A form that only adds a final "a" ("taka") is formal transliteration of a
    silent vowel, which nobody types in a query.
    """
    return (
        other != form
        and other != f"{form}a"
        and _one_letter_apart(form, other)
        and phonetic_key(form) == phonetic_key(other)
    )


def spelling_alternatives(
    attestations: Iterable[Attestation], english_words: Collection[str]
) -> dict[str, str]:
    """Map a Roman form to the best-attested other spelling of the same word.

    A form belongs to the Devanagari word it most often writes, so a stray "kya"
    for किया never links "kya" to "kiya". English words are never swapped and never
    swapped in: "he" may spell है, but it would read as a different word here.
    """
    readings: dict[str, Counter[str]] = {}
    for native, roman, count in attestations:
        readings.setdefault(roman.lower(), Counter())[native] += count

    spellings: dict[str, Counter[str]] = {}
    for form, natives in readings.items():
        native = min(natives, key=lambda item: (-natives[item], item))
        spellings.setdefault(native, Counter())[form] = natives[native]

    alternatives: dict[str, str] = {}
    for forms in spellings.values():
        usable = [
            form
            for form, count in forms.items()
            if count >= MIN_ATTESTATIONS and form not in english_words
        ]
        for form in forms:
            options = [other for other in usable if _is_variant(form, other)]
            if options and form not in english_words:
                alternatives[form] = min(options, key=lambda item: (-forms[item], item))
    return alternatives


def respell(text: str, alternatives: dict[str, str]) -> str:
    """Swap every word that has an alternative, keeping everything else verbatim."""

    def swap(match: re.Match[str]) -> str:
        word = match.group(0)
        other = alternatives.get(word.lower())
        if other is None:
            return word
        return other.capitalize() if word[0].isupper() else other

    return _WORD.sub(swap, text)


def respell_queries(
    queries: Sequence[Query], alternatives: dict[str, str]
) -> tuple[list[Query], dict[str, int]]:
    """Respell queries, keeping only those that changed."""
    kept: list[Query] = []
    words_changed = 0
    for query in queries:
        text = respell(query.text, alternatives)
        changed = sum(old != new for old, new in zip(tokenize(query.text), tokenize(text)))
        if changed:
            words_changed += changed
            tags = [*query.tags, "spelling_variant"]
            kept.append(query.model_copy(update={"text": text, "tags": tags}))
    return kept, {"unchanged": len(queries) - len(kept), "words_changed": words_changed}


def build(client: PoliteClient, out_dir: Path = PROXY_DIR) -> dict[str, int]:
    """Write the respelled set beside its parent, which must be built first."""
    parent = out_dir / PARENT_SET
    docs = read_jsonl(parent / DOCS_NAME, Doc)
    queries = read_jsonl(parent / QUERIES_NAME, Query)
    qrels = read_jsonl(parent / QRELS_NAME, Qrel)

    english_words = {token for doc in docs for token in tokenize(doc.text)}
    attestations = fetch_attestations(client)
    alternatives = spelling_alternatives(attestations, english_words)
    respelled, stats = respell_queries(queries, alternatives)
    kept = {query.query_id for query in respelled}
    kept_qrels = [qrel for qrel in qrels if qrel.query_id in kept]
    written = write_query_set(out_dir / RESPELLED_SET, docs, respelled, kept_qrels, EXPECTED_COUNTS)
    return {
        **written,
        **stats,
        "attested_pairs": len(attestations),
        "alternatives": len(alternatives),
    }
