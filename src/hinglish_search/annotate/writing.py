"""Write mode: people type queries from their own needs.

Nothing in this module reads the corpus, and it must stay that way. A writer who
has seen a document echoes it, and then the benchmark measures echoes.

The rules checked here run again at the freeze in ``testset.validate_queries``.
Catching them while someone is typing is what makes them cheap: a duplicate found
at the freeze means asking a friend what they meant weeks later.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence

from hinglish_search.annotate.store import NotFound, Refused, Store
from hinglish_search.annotate.topics import topic_by_id
from hinglish_search.schema import QUERY_TAGS, Query
from hinglish_search.testset import MAX_WRITER_SHARE, MIN_WRITERS, QUERIES_NAME
from hinglish_search.text import has_devanagari, is_mixed_script, normalize, tokenize

TARGET_QUERIES = 500
SHORT_MAX_TOKENS = 3
LONG_MIN_TOKENS = 10
MAX_QUERY_CHARS = 300  # longer than this is a paste, not a query

AUTO_TAGS = ("short", "long", "mixed_script")

# In plain words, with no example queries: an example here would become the spelling
# everyone copies. No commas either, because a Google Form joins ticked boxes with
# commas, so a label holding one could never be read back.
TAG_LABELS = {
    "roman_hindi": "Hindi in English letters",
    "code_mixed": "Hindi and English mixed",
    "spelling_variant": "My own spelling of a word",
    "typo": "A slip I left in",
    "casual": "Like talking to a friend",
    "english": "Plain English",
}

_PSEUDONYM = re.compile(r"[a-z0-9][a-z0-9_-]{1,23}")
_LINE_BREAKS = re.compile(r"\s*[\r\n]+\s*")
_QUERY_ID = re.compile(r"q(\d+)")

# The set gets published under CC BY 4.0, and people do type these: MEDIQ's real
# queries hold phone-like numbers despite its no-PII statement.
_PERSONAL_DETAILS = (
    (re.compile(r"(?:\d[ -]?){10,}"), "a phone, account or Aadhaar number"),
    (re.compile(r"\b[a-z]{5}\d{4}[a-z]\b", re.IGNORECASE), "a PAN"),
    (re.compile(r"\S+@\S+"), "an email or UPI address"),
)


class Duplicate(Refused):
    """This text is already in the set."""


def clean_pseudonym(raw: str) -> str:
    """Fold a pseudonym to one spelling, and refuse anything that looks like a person.

    Folding keeps "Chai" and "chai" one writer, so nobody counts twice toward the
    gate's minimum number of writers. Spaces and @ are refused because a full name
    or an email address needs them.
    """
    pseudonym = raw.strip().casefold()
    if not _PSEUDONYM.fullmatch(pseudonym):
        raise Refused("Pick one made-up word, 2 to 24 letters or digits. Not your real name.")
    return pseudonym


def sign_in(store: Store, pseudonym: str, grant: bool) -> str:
    """Record a person's CC BY 4.0 grant, which must come before their first row."""
    pseudonym = clean_pseudonym(pseudonym)
    with store.locked():
        if not grant and pseudonym not in store.granted():
            raise Refused("Your work can only join the test set under the CC BY 4.0 grant.")
        store.record_grant(pseudonym, via="app")
    return pseudonym


def writers_without_grant(store: Store) -> list[str]:
    """Writers whose rows could not be published. The freeze refuses if there are any."""
    return sorted({query.author or "?" for query in store.written()} - store.granted())


def auto_tags(text: str) -> list[str]:
    """The tags a machine can set, so nobody has to count words."""
    size = len(tokenize(text))
    tags = []
    if size <= SHORT_MAX_TOKENS:
        tags.append("short")
    if size >= LONG_MIN_TOKENS:
        tags.append("long")
    if is_mixed_script(text):
        tags.append("mixed_script")
    return tags


def check_text(raw: str) -> str:
    """Tidy a typed query and refuse what cannot enter the set. Spelling is untouched."""
    text = _LINE_BREAKS.sub(" ", raw).strip()
    if not tokenize(text):
        raise Refused("Type a query first.")
    if len(text) > MAX_QUERY_CHARS:
        raise Refused(f"That is longer than a search, over {MAX_QUERY_CHARS} characters.")
    if has_devanagari(text) and not is_mixed_script(text):
        raise Refused("Type it in English letters, as on a phone. A Hindi word or two is fine.")
    for pattern, what in _PERSONAL_DETAILS:
        if pattern.search(text):
            raise Refused(f"This looks like {what}. Leave real details out: this gets published.")
    return text


def merge_tags(text: str, ticked: Iterable[str]) -> list[str]:
    """Combine a writer's ticks with the machine's tags, in the schema's order.

    A tick on a machine-set tag is dropped, because the text decides those.
    """
    chosen = set(ticked) - set(AUTO_TAGS)
    unknown = sorted(chosen - set(QUERY_TAGS))
    if unknown:
        raise Refused(f"Unknown tags: {', '.join(unknown)}")
    chosen |= set(auto_tags(text))
    return [tag for tag in QUERY_TAGS if tag in chosen]


def refuse_duplicate(written: Iterable[Query], text: str, ignoring: str | None = None) -> None:
    """Refuse text the freeze would reject, using the freeze's own comparison."""
    key = normalize(text)
    if any(query.query_id != ignoring and normalize(query.text) == key for query in written):
        raise Duplicate("That query is already in the set. Try another need.")


def preview(store: Store, text: str, ignoring: str | None = None) -> dict:
    """Check a query before the tag step, so a problem shows up at the first Enter."""
    store.require_writing()
    text = check_text(text)
    refuse_duplicate(store.written(), text, ignoring)
    return {"text": text, "auto_tags": auto_tags(text)}


def next_query_id(written: Iterable[Query]) -> str:
    numbers = [int(match[1]) for query in written if (match := _QUERY_ID.fullmatch(query.query_id))]
    return f"q{max(numbers, default=0) + 1:04d}"


def new_query(
    written: Sequence[Query],
    writer: str,
    text: str,
    ticked: Iterable[str] = (),
    domain: str | None = None,
    situation: str | None = None,
) -> Query:
    """Build the next query row. It is always human-written, by the named pseudonym."""
    return Query(
        query_id=next_query_id(written),
        text=text,
        tags=merge_tags(text, ticked),
        domain=domain,
        situation=situation,
        provenance="human",
        author=writer,
    )


def add_query(
    store: Store,
    writer: str,
    text: str,
    ticked: Iterable[str] = (),
    topic_id: str | None = None,
) -> Query:
    """Append one query. The domain comes from the topic, never from the writer."""
    writer = clean_pseudonym(writer)
    text = check_text(text)
    topic = topic_by_id(topic_id) if topic_id else None
    with store.locked():
        store.require_writing()
        store.require_grant(writer)
        written = store.written()
        refuse_duplicate(written, text)
        query = new_query(
            written,
            writer,
            text,
            ticked,
            topic.domain if topic else None,
            topic.topic_id if topic else None,
        )
        store.append(QUERIES_NAME, query)
    return query


def _own_query(queries: Sequence[Query], query_id: str, writer: str) -> Query:
    query = next((item for item in queries if item.query_id == query_id), None)
    if query is None:
        raise NotFound(f"No query {query_id}.")
    if query.author != writer:
        raise Refused("That query belongs to another writer.")
    return query


def edit_query(
    store: Store, writer: str, query_id: str, text: str, ticked: Iterable[str] = ()
) -> Query:
    """Let writers fix their own rows, but only before the freeze."""
    writer = clean_pseudonym(writer)
    text = check_text(text)
    with store.locked():
        store.require_writing()
        queries = store.queries()
        query = _own_query(queries, query_id, writer)
        refuse_duplicate(queries, text, ignoring=query_id)
        updated = query.model_copy(update={"text": text, "tags": merge_tags(text, ticked)})
        store.replace(
            QUERIES_NAME, [updated if item.query_id == query_id else item for item in queries]
        )
    return updated


def delete_query(store: Store, writer: str, query_id: str) -> None:
    """Let writers drop their own rows, but only before the freeze."""
    writer = clean_pseudonym(writer)
    with store.locked():
        store.require_writing()
        queries = store.queries()
        _own_query(queries, query_id, writer)
        store.replace(QUERIES_NAME, [item for item in queries if item.query_id != query_id])


def writer_queries(store: Store, writer: str) -> list[Query]:
    """One writer's own rows. Other people's text stays hidden so styles do not spread."""
    writer = clean_pseudonym(writer)
    return [query for query in store.queries() if query.author == writer]


def progress(store: Store) -> dict:
    """Live counts by writer and by tag. Counts only, never anyone's text."""
    queries = store.written()
    total = len(queries)
    by_writer = Counter(query.author or "?" for query in queries)
    by_tag = Counter(tag for query in queries for tag in query.tags)
    return {
        "total": total,
        "target": TARGET_QUERIES,
        "min_writers": MIN_WRITERS,
        "max_writer_share": MAX_WRITER_SHARE,
        "writers": [
            {"writer": writer, "queries": count, "share": count / total}
            for writer, count in by_writer.most_common()
        ],
        "tags": {tag: by_tag.get(tag, 0) for tag in QUERY_TAGS},
    }
