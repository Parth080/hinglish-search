"""Judge mode: people decide which pooled documents answer each frozen query.

A freeze of the judgments checks four things, and each one shapes this module:

* One row per query and document. Re-judging replaces the row, and a second judge's
  rows live in their own file.
* Every judgment names a real query. A no-answer query takes its zeros with it.
* Every judgment names a real document, including ones found through search.
* Every query has an answer. A query with only zeros stays in the queue until
  someone finds an answer or marks it as having none.

Query text is read-only here. There is no call in this module that changes it, and
moving a query to ``no_answer.jsonl`` leaves the frozen fingerprint unchanged.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from hinglish_search.annotate.pool import file_sha256
from hinglish_search.annotate.store import (
    NO_ANSWER_QRELS_NAME,
    SECOND_QRELS_NAME,
    NotFound,
    Refused,
    StageError,
    Store,
)
from hinglish_search.annotate.writing import clean_pseudonym
from hinglish_search.paths import DOCS_PATH
from hinglish_search.schema import Doc, Qrel, Query, read_jsonl
from hinglish_search.testset import NO_ANSWER_NAME, QRELS_NAME, QUERIES_NAME
from hinglish_search.text import tokenize

Mode = Literal["first", "second"]

SECOND_FRACTION = 0.1
SECOND_SALT = "hinglish-search-second-judge-v1"
SEARCH_LIMIT = 20

OPEN = "open"  # some pooled documents have no judgment yet
NEEDS_ANSWER = "needs_answer"  # all judged, all zero, and nobody has decided what that means
DONE = "done"


def second_sample(query_ids: Iterable[str]) -> list[str]:
    """The fixed 10% of queries a second person judges."""

    def order(query_id: str) -> bytes:
        return hashlib.sha256(f"{SECOND_SALT}:{query_id}".encode()).digest()

    ordered = sorted(query_ids, key=order)
    return sorted(ordered[: math.ceil(SECOND_FRACTION * len(ordered))])


class Corpus:
    """The documents, with word search for answers the pool missed."""

    def __init__(self, docs: Sequence[Doc]) -> None:
        self.docs = {doc.doc_id: doc for doc in docs}
        self._titles = {doc.doc_id: set(tokenize(doc.title)) for doc in docs}
        self._bodies = {doc.doc_id: set(tokenize(doc.text)) for doc in docs}

    def search(self, text: str, limit: int = SEARCH_LIMIT) -> list[Doc]:
        """Documents holding the most typed words, with title matches first.

        A word matches on its start, so "refund" finds "refunds". The search is
        deliberately plain: a judge types the word they want, and a model's ranking
        here would bring back the systems under test.
        """
        terms = set(tokenize(text))

        def matches(words: set[str]) -> int:
            return sum(any(word.startswith(term) for word in words) for term in terms)

        hits = []
        for doc_id in self.docs:
            in_title = matches(self._titles[doc_id])
            anywhere = matches(self._titles[doc_id] | self._bodies[doc_id])
            if anywhere:
                hits.append((-anywhere, -in_title, doc_id))
        return [self.docs[doc_id] for _, _, doc_id in sorted(hits)[:limit]]


class JudgingDocs:
    """Hands out the corpus only while judging is open.

    This is the one road to documents in the app. Before the freeze it refuses, so
    no route can show a document to someone who is still writing queries.
    """

    def __init__(self, store: Store, docs_path: Path = DOCS_PATH) -> None:
        self._store = store
        self._path = Path(docs_path)
        self._stamp: tuple[int, int] | None = None
        self._corpus: Corpus | None = None

    def get(self) -> Corpus:
        self._store.require_judging()
        if not self._path.exists():
            raise StageError(f"No corpus at {self._path}.")
        status = self._path.stat()
        stamp = (status.st_mtime_ns, status.st_size)
        if stamp != self._stamp or self._corpus is None:
            meta = self._store.pool_meta() or {}
            if meta.get("corpus_sha256") != file_sha256(self._path):
                raise StageError("The corpus changed after pooling. Pool again before judging.")
            self._corpus = Corpus(read_jsonl(self._path, Doc))
            self._stamp = stamp
        return self._corpus


def _by_query(rows: Iterable[Qrel]) -> dict[str, dict[str, Qrel]]:
    table: dict[str, dict[str, Qrel]] = {}
    for row in rows:
        table.setdefault(row.query_id, {})[row.doc_id] = row
    return table


def _judges(rows: dict[str, Qrel]) -> set[str | None]:
    return {row.judge for row in rows.values()}


@dataclass(frozen=True)
class Snapshot:
    """The judging files as they stand, read once per request."""

    queries: dict[str, Query]  # everything written
    open_ids: list[str]  # still in queries.jsonl, in written order
    pool: dict[str, list[str]]
    first: dict[str, dict[str, Qrel]]  # query id, then doc id
    second: dict[str, dict[str, Qrel]]

    def status(self, query_id: str) -> str:
        rows = self.first.get(query_id, {})
        if any(doc_id not in rows for doc_id in self.pool.get(query_id, [])):
            return OPEN
        return DONE if any(row.relevance > 0 for row in rows.values()) else NEEDS_ANSWER

    def second_done(self, query_id: str) -> bool:
        rows = self.second.get(query_id, {})
        return all(doc_id in rows for doc_id in self.pool.get(query_id, []))


def take_snapshot(store: Store) -> Snapshot:
    written = store.written()
    return Snapshot(
        queries={query.query_id: query for query in written},
        open_ids=[query.query_id for query in store.queries()],
        pool=store.pool(),
        first=_by_query(store.qrels() + store.no_answer_qrels()),
        second=_by_query(store.second_qrels()),
    )


def _pick_first(snapshot: Snapshot, judge: str) -> str | None:
    """Finish what this judge started, then take untouched queries, then the rest."""
    waiting = [
        query_id
        for query_id in snapshot.open_ids
        if snapshot.status(query_id) != DONE
        and judge not in _judges(snapshot.second.get(query_id, {}))
    ]
    mine = [item for item in waiting if judge in _judges(snapshot.first.get(item, {}))]
    untouched = [item for item in waiting if not snapshot.first.get(item)]
    return next(iter(mine + untouched + waiting), None)


def _pick_second(snapshot: Snapshot, judge: str) -> str | None:
    for query_id in second_sample(snapshot.pool):
        own_work = judge in _judges(snapshot.first.get(query_id, {}))
        if not own_work and not snapshot.second_done(query_id):
            return query_id
    return None


def _check_access(snapshot: Snapshot, judge: str, query_id: str, mode: Mode) -> None:
    """Keep each pass to its queries, and keep one person out of both passes."""
    if mode == "first" and query_id not in snapshot.open_ids:
        raise NotFound(f"Query {query_id} is not waiting for judgments.")
    if mode == "second" and query_id not in second_sample(snapshot.pool):
        raise NotFound(f"Query {query_id} is not in the second judge's sample.")
    other_pass = snapshot.second if mode == "first" else snapshot.first
    if judge in _judges(other_pass.get(query_id, {})):
        raise Refused("You judged this query in the other pass. It needs a different person.")


def _doc_view(doc: Doc, rows: dict[str, Qrel]) -> dict:
    """What a judge sees: the words on the page and no hint of where they came from."""
    row = rows.get(doc.doc_id)
    return {
        "doc_id": doc.doc_id,
        "title": doc.title,
        "text": doc.text,
        "grade": row.relevance if row else None,
    }


def _query_view(snapshot: Snapshot, corpus: Corpus, query_id: str, mode: Mode) -> dict:
    """One query with its documents.

    A second judge sees only their own pass, on the pooled documents alone. Rows from
    the first pass, or documents it found by searching, would no longer be blind.
    """
    pooled = snapshot.pool.get(query_id, [])
    rows = (snapshot.first if mode == "first" else snapshot.second).get(query_id, {})
    found_by_search = [doc_id for doc_id in rows if doc_id not in pooled]
    return {
        "query_id": query_id,
        "text": snapshot.queries[query_id].text,
        "status": snapshot.status(query_id) if mode == "first" else None,
        "docs": [_doc_view(corpus.docs[doc_id], rows) for doc_id in pooled + found_by_search],
    }


def _counts(snapshot: Snapshot, mode: Mode) -> dict:
    if mode == "second":
        sample = second_sample(snapshot.pool)
        return {"total": len(sample), "done": sum(snapshot.second_done(item) for item in sample)}
    moved = len(snapshot.queries) - len(snapshot.open_ids)
    finished = sum(snapshot.status(item) == DONE for item in snapshot.open_ids)
    return {"total": len(snapshot.queries), "done": finished + moved}


def next_view(store: Store, corpus: Corpus, judge: str, mode: Mode = "first") -> dict:
    """The next query for this judge, or ``query: None`` when none is left."""
    judge = clean_pseudonym(judge)
    snapshot = take_snapshot(store)
    query_id = (_pick_first if mode == "first" else _pick_second)(snapshot, judge)
    view = _query_view(snapshot, corpus, query_id, mode) if query_id else None
    return {"query": view, "counts": _counts(snapshot, mode)}


def query_view(
    store: Store, corpus: Corpus, judge: str, query_id: str, mode: Mode = "first"
) -> dict:
    """One named query, for stepping back to fix a judgment."""
    judge = clean_pseudonym(judge)
    snapshot = take_snapshot(store)
    _check_access(snapshot, judge, query_id, mode)
    return {
        "query": _query_view(snapshot, corpus, query_id, mode),
        "counts": _counts(snapshot, mode),
    }


def search_view(corpus: Corpus, text: str) -> list[dict]:
    return [_doc_view(doc, {}) for doc in corpus.search(text)]


def _upsert(store: Store, name: str, new: Qrel) -> None:
    """Keep one row per query and document. A judge may change only their own."""
    rows = store.read(name, Qrel)
    key = (new.query_id, new.doc_id)
    old = next((row for row in rows if (row.query_id, row.doc_id) == key), None)
    if old is None:
        store.append(name, new)
    elif old.judge != new.judge:
        raise Refused(f"{old.judge} already judged this document. Ask them to change it.")
    elif old.relevance != new.relevance:
        store.replace(name, [new if row is old else row for row in rows])


def save_judgment(
    store: Store,
    corpus: Corpus,
    judge: str,
    query_id: str,
    doc_id: str,
    relevance: Literal[0, 1, 2],
    mode: Mode = "first",
) -> dict:
    """Record one judgment, including zeros. Returns the query's state afterwards."""
    judge = clean_pseudonym(judge)
    if doc_id not in corpus.docs:
        raise NotFound(f"No document {doc_id}.")
    row = Qrel(query_id=query_id, doc_id=doc_id, relevance=relevance, judge=judge)
    with store.locked():
        store.require_judging()
        store.require_grant(judge)
        snapshot = take_snapshot(store)
        _check_access(snapshot, judge, query_id, mode)
        if mode == "second" and doc_id not in snapshot.pool[query_id]:
            raise Refused("The second judge works on pooled documents only.")
        _upsert(store, QRELS_NAME if mode == "first" else SECOND_QRELS_NAME, row)
        snapshot = take_snapshot(store)
    return {
        "status": snapshot.status(query_id) if mode == "first" else None,
        "counts": _counts(snapshot, mode),
    }


def mark_no_answer(store: Store, judge: str, query_id: str) -> None:
    """Move a query to ``no_answer.jsonl``, with its zeros, once all of it was checked.

    Every pooled document must be judged first: a stray key on the first document
    must not throw away a query whose answer was the next document down.
    """
    judge = clean_pseudonym(judge)
    with store.locked():
        store.require_judging()
        store.require_grant(judge)
        snapshot = take_snapshot(store)
        _check_access(snapshot, judge, query_id, "first")
        if snapshot.status(query_id) == OPEN:
            raise Refused("Judge every document first. The answer may be the next one.")
        if snapshot.status(query_id) == DONE:
            raise Refused("A document here helps, so the query has an answer. Set it to 0 first.")

        # Copies are written before anything is removed, so an interruption can leave
        # a row in two files, which the fingerprint check catches, but never in none.
        for row in snapshot.first.get(query_id, {}).values():
            store.append(NO_ANSWER_QRELS_NAME, row)
        store.append(NO_ANSWER_NAME, snapshot.queries[query_id])
        store.replace(QRELS_NAME, [row for row in store.qrels() if row.query_id != query_id])
        store.replace(
            QUERIES_NAME, [query for query in store.queries() if query.query_id != query_id]
        )


def restore_query(store: Store, query_id: str) -> None:
    """Undo ``mark_no_answer``. Its judgments come back too."""
    with store.locked():
        store.require_judging()
        moved = store.no_answer()
        query = next((item for item in moved if item.query_id == query_id), None)
        if query is None:
            raise NotFound(f"Query {query_id} is not marked as having no answer.")
        parked = store.no_answer_qrels()
        store.append(QUERIES_NAME, query)
        for row in parked:
            if row.query_id == query_id:
                store.append(QRELS_NAME, row)
        store.replace(NO_ANSWER_NAME, [item for item in moved if item.query_id != query_id])
        store.replace(NO_ANSWER_QRELS_NAME, [row for row in parked if row.query_id != query_id])


def judging_progress(store: Store) -> dict:
    """Counts for the coverage report. Nothing here needs the corpus."""
    snapshot = take_snapshot(store)
    statuses = [snapshot.status(query_id) for query_id in snapshot.open_ids]
    sample = second_sample(snapshot.pool)
    pooled = {(query_id, doc_id) for query_id, ids in snapshot.pool.items() for doc_id in ids}
    judged = {(query_id, doc_id) for query_id, rows in snapshot.first.items() for doc_id in rows}
    return {
        "pooled_pairs": len(pooled),
        "judged_pairs": len(pooled & judged),
        "found_by_search": len(judged - pooled),
        "queries_open": statuses.count(OPEN),
        "queries_need_answer": statuses.count(NEEDS_ANSWER),
        "queries_done": statuses.count(DONE),
        "second_sample": len(sample),
        "second_done": sum(snapshot.second_done(item) for item in sample),
    }
