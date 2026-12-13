"""Kisan Call Centre transcripts: farmers' queries and advisers' answers. Dormant.

This adapter needs the user's own data.gov.in key, so it is off by default and has
never run against the real API. Its tests use an invented fixture. Its rules were
tuned by replaying them on a saved research copy of a third-party mirror, which is
not a data source: nothing from it is kept here. Treat field names and paging as
unconfirmed until the first real run.

* Official API only. Mirrors carry no licence, and the key embedded in the
  data.gov.in web page was not issued to this project, so neither is used.
* The key never reaches a url. ``PoliteClient`` writes urls into cache files and
  error messages, so a transport adds the key at the last moment, for the API host
  alone.
* Rows are call notes, not reference documents. Only answers that stand alone are
  kept: the most frequent "answers" are "na", registration notices and thanks for
  calling. Weather and market rows expire within days, so they go too.
* GODL does not cover personal information. A row whose answer holds one person's
  record is dropped. Names and phone-like numbers are scrubbed from the rest. Every
  document is marked ``adapted``, because every row passes through the scrubber and
  none is presented as verbatim.
* Each row gets its own url fragment, because a row is the unit of "page" here.
* KCC is held out of training. Its rows are never mined for training queries.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import httpx

from hinglish_search.corpus.fetch import FetchError, PoliteClient
from hinglish_search.corpus.sources import SourceAdapter
from hinglish_search.paths import CACHE_DIR
from hinglish_search.schema import Doc, Language, Source
from hinglish_search.text import normalize

API_KEY_ENV = "DATA_GOV_IN_API_KEY"
API_HOST = "api.data.gov.in"
API_URL = f"https://{API_HOST}/resource/cef25fe2-9231-4128-8aec-2c948fedd43f"
RESOURCE_URL = (
    "https://www.data.gov.in/resource/kisan-call-centre-kcc-transcripts-farmers-queries-answers"
)
# The national copy of GODL sits on a host barred by robots. This sibling portal's copy
# is the one that was read.
LICENSE_URL = "https://smartcities.data.gov.in/government-open-data-license-india"
DATA_NAME = "Kisan Call Centre (KCC) - Transcripts of farmers queries & answers"
DATA_PROVIDER = (
    "Ministry of Agriculture and Farmers Welfare, Department of Agriculture and Farmers Welfare"
)

PAGE_SIZE = 1000
MAX_PAGES = 40  # pages are spread across the whole table, so early rows do not dominate
MIN_ANSWER_CHARS = 40
MAX_REFERRAL_CHARS = 160  # a longer answer that ends in "contact your officer" still answers
MIN_SCRIPT_SHARE = 0.6
MIN_ROMAN_HINDI_WORDS = 2

NAME_MARK = "[name]"
NUMBER_MARK = "[number]"
EMAIL_MARK = "[email]"

_UNUSABLE_QUERY_TYPE = re.compile(r"weather|market", re.IGNORECASE)
_MOJIBAKE = re.compile(r"\?{3,}|\ufffd")

# Notes about the call, not answers to the question.
_CALL_NOTE = re.compile(
    r"""
    thank | thanx | धन्यवाद
    | registration\s+process | registered\s+successfully | successfully\s+(?:completed|registered)
    | (?:blank|test|incomplete|disconnected|dropped)\s+call | call\s+(?:disconnected|dropped)
    | information\s+(?:is\s+|was\s+)?(?:given|provided) | given\s+(?:necessary\s+)?information
    | (?:details?|answer|info)\s+(?:is\s+|was\s+)?given | जानकारी\s+दी\s+ग[ईयी]
    | \btold\s+(?:him|her|the\s+farmer|farmer)\b | \bcall\s+(?:after|back|again)\b | transfer
    """,
    re.IGNORECASE | re.VERBOSE,
)
_REFERRAL = re.compile(r"contact|contect|visit|संपर्क|कॉल\s+करें", re.IGNORECASE)

_MARATHI = re.compile(r"(?:^|\s)(?:आहे|आहेत|आणि|करावी|करावे|मध्ये|साठी|नाही|घ्यावी)(?=$|[\s,.।])")
_HINDI = re.compile(r"(?:^|\s)(?:है|हैं|करें|करे|के|का|की|में|और|को|से)(?=$|[\s,.।])")
_ROMAN_HINDI = re.compile(
    r"\b(?:ka|ke|ki|ko|se|me|mein|hai|hain|aur|kare|karen|karein|liye|nahi|chahiye)\b",
    re.IGNORECASE,
)

_PERSON_CUE = r"""
    \b(?:(?:farmer|kisan|applicant|beneficiary|father|husband|pita|pati)(?:'?s)?\s*
        (?:name|ka\s+naam|ka\s+nam)|my\s+name|name\s+is|mera\s+naam|mera\s+nam)\b
    (?:\s*(?:is|hai))?\s*[:\-]?\s*
  | (?:किसान|पिता|पति)\s+का\s+नाम\s*[:\-]?\s*
  | मेरा\s+नाम\s*[:\-]?\s*
"""
# A word is anything but space and punctuation. A class such as \w would stop at
# Devanagari vowel signs and leave the rest of a Hindi name behind.
_NAME_WORDS = r"(?:[^\s\d,;:.।|/()\[\]]+\s*){1,3}"
_NAME = re.compile(
    rf"""(?P<cue>{_PERSON_CUE}
      | \b(?:mr|mrs|ms|shri|sri|smt|shrimati)\b\.?\s+
      | (?:श्री|श्रीमती|सुश्री)\s+
    ){_NAME_WORDS}""",
    re.IGNORECASE | re.VERBOSE,
)
# An answer holding one person's record, such as a pasted scheme status, is not an
# answer to anyone else, and scrubbing cannot be trusted to catch all of it.
_PERSONAL_RECORD = re.compile(
    rf"""
    {_PERSON_CUE}
    | \*{{3,}}\s*\d+
    | \b(?:mobile|mob|phone|contact|aadhaar|aadhar|account|registration|reg|application)\b
        \s*(?:no\b|number\b|id\b)?\.?\s*[:=]
    | (?:मोबाइल|आधार|खाता|पंजीकरण|आवेदन)\s*(?:नंबर|संख्या|क्रमांक)?\s*[:=]
    """,
    re.IGNORECASE | re.VERBOSE,
)
_PHONE_LIKE = re.compile(r"(?<![\d.,])\+?\d(?:[\s-]?\d){8,}(?!\d)")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


class _KeyedTransport(httpx.BaseTransport):
    """Adds the key to a copy of each API request, so it stays out of every url we keep.

    ``PoliteClient`` only ever sees the url without the key. The key goes to the API
    host alone, which matters if the API ever redirects elsewhere.
    """

    def __init__(self, key: str, inner: httpx.BaseTransport) -> None:
        self._key = key
        self._inner = inner

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == API_HOST:
            keyed_url = request.url.copy_set_param("api-key", self._key)
            request = httpx.Request(
                request.method, keyed_url, headers=request.headers, extensions=request.extensions
            )
        return self._inner.handle_request(request)

    def close(self) -> None:
        self._inner.close()


def scrub(text: str) -> str:
    """Remove names after a clear cue, and anything that reads as a contact detail.

    A name with no cue cannot be found by rule, so a reader must still check any row
    before it is published. Scrubbing errs towards removing too much.
    """
    text = _NAME.sub(lambda match: f"{match['cue']}{NAME_MARK} ", text)
    text = _EMAIL.sub(EMAIL_MARK, text)
    text = _PHONE_LIKE.sub(NUMBER_MARK, text)
    return " ".join(text.split())


def stands_alone(answer: str) -> bool:
    """True if an answer tells a reader something without the call around it."""
    if len(answer) < MIN_ANSWER_CHARS or _MOJIBAKE.search(answer):
        return False
    if _CALL_NOTE.search(answer):
        return False
    return not (len(answer) <= MAX_REFERRAL_CHARS and _REFERRAL.search(answer))


def answer_language(answer: str) -> Language | None:
    """English or Hindi, or None for anything else.

    Devanagari alone does not prove Hindi, because Marathi uses it too. KCC also
    holds Tamil, Punjabi, Gujarati, Bengali and Kannada answers, and Hindi typed in
    Roman letters. The schema has no language for these, so they go.
    """
    letters = [char for char in answer if char.isalpha()]
    if not letters:
        return None
    devanagari = sum("ऀ" <= char <= "ॿ" for char in letters) / len(letters)
    latin = sum(char.isascii() for char in letters) / len(letters)
    if devanagari >= MIN_SCRIPT_SHARE:
        return "hi" if _HINDI.search(answer) and not _MARATHI.search(answer) else None
    if latin >= MIN_SCRIPT_SHARE:
        roman_hindi = len(_ROMAN_HINDI.findall(answer)) >= MIN_ROMAN_HINDI_WORDS
        return None if roman_hindi else "en"
    return None


def row_to_doc(row: dict[str, object], retrieved_on: str) -> Doc | None:
    """One API record as a document, or None if the row is not usable.

    Field names are matched without case, because the portal's metadata writes
    ``KccAns`` and its API has not been seen.
    """
    fields = {key.lower(): str(value or "").strip() for key, value in row.items()}
    raw_answer = fields.get("kccans", "")
    if _UNUSABLE_QUERY_TYPE.search(fields.get("querytype", "")):
        return None
    if _PERSONAL_RECORD.search(raw_answer):
        return None
    question = scrub(fields.get("querytext", ""))
    answer = scrub(raw_answer)
    if not question or not stands_alone(answer):
        return None
    lang = answer_language(answer)
    if lang is None:
        return None
    digest = hashlib.sha256(normalize(answer).encode()).hexdigest()[:16]
    return Doc(
        doc_id=f"kcc-{digest}",
        source_id="kcc",
        domain="agriculture",
        lang=lang,
        title=question,
        text=answer,
        url=f"{RESOURCE_URL}#row-{digest}",
        adapted=True,
        retrieved_on=retrieved_on,
    )


def _read_page(client: PoliteClient, offset: int) -> tuple[dict[str, object], str]:
    """One page of the API, and the date it was fetched."""
    url = f"{API_URL}?format=json&limit={PAGE_SIZE}&offset={offset}"
    page = client.get(url)
    if page.status != 200:
        raise FetchError(f"{url}: HTTP {page.status}")
    payload = json.loads(page.text)
    if payload.get("status") not in (None, "ok"):
        raise FetchError(f"{url}: {payload.get('message', payload.get('status'))}")
    return payload, page.fetched_at[:10]


def iter_rows(client: PoliteClient) -> Iterator[tuple[dict[str, object], str]]:
    """Rows from pages spread evenly across the table, with their fetch dates.

    The table's order is unknown, and reading from the top could mean one state and
    one season. Paging by a fixed stride needs only ``offset``, ``limit`` and
    ``total``, which the portal documents.
    """
    first, retrieved_on = _read_page(client, 0)
    total = int(first.get("total", 0))
    for record in first.get("records", []):
        yield record, retrieved_on
    stride = max(PAGE_SIZE, total // MAX_PAGES)
    for offset in range(stride, total, stride):
        payload, retrieved_on = _read_page(client, offset)
        for record in payload.get("records", []):
            yield record, retrieved_on


def build_docs(rows: Iterable[tuple[dict[str, object], str]]) -> Iterator[Doc]:
    """Usable rows as documents, one per distinct answer."""
    seen: set[str] = set()
    for row, retrieved_on in rows:
        doc = row_to_doc(row, retrieved_on)
        if doc is not None and doc.doc_id not in seen:
            seen.add(doc.doc_id)
            yield doc


class KccAdapter(SourceAdapter):
    source = Source(
        source_id="kcc",
        name=DATA_NAME,
        publisher=DATA_PROVIDER,
        domain="agriculture",
        url=RESOURCE_URL,
        languages=["en", "hi"],
        license_class="explicit-open-licence",
        license_url=LICENSE_URL,
        license_quote=(
            "subject to the conditions listed under section 4 and 7 of this document, all users "
            "are provided a worldwide, royalty-free, non-exclusive license to use, adapt, publish "
            "(either in original, or in adapted and/or derivative forms), translate, display, "
            "add value, and create derivative works (including products and services), for all "
            "lawful commercial and non-commercial purposes, and for the duration of existence of "
            "such rights over the data or information. | Resource page footer: Content is owned "
            "by the respective Ministries/Departments/Organizations and licensed under the "
            "Government Open Data License-India."
        ),
        # GODL's section 5 template. The dates are the resource's release on the saved page.
        attribution=(
            f"{DATA_PROVIDER}, 2024, {DATA_NAME}, Open Government Data Platform India, 12/07, "
            f"{RESOURCE_URL}. Published under Government Open Data License - India: {LICENSE_URL}. "
            "Personal data scrubbed and rows adapted. The data provider does not endorse this use."
        ),
        retrieved_on="2026-11-01",
    )
    enabled_by_default = False
    requires_env = (API_KEY_ENV,)

    def __init__(
        self,
        transport: httpx.BaseTransport | None = None,
        cache_dir: Path = CACHE_DIR / "http",
    ) -> None:
        self._transport = transport
        self._cache_dir = cache_dir

    def collect(self, client: PoliteClient) -> Iterable[Doc]:
        """Read the API through a client of its own, so the key stays in the transport."""
        if not client.robots_allows(API_URL):
            raise PermissionError(f"robots.txt forbids {API_URL}")
        keyed = _KeyedTransport(os.environ[API_KEY_ENV], self._transport or httpx.HTTPTransport())
        with PoliteClient(cache_dir=self._cache_dir, transport=keyed) as api:
            yield from build_docs(iter_rows(api))


ADAPTER = KccAdapter()
