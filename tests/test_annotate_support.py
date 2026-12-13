"""Builders shared by the annotate tests. This file holds no tests of its own."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from hinglish_search.annotate.judging import Corpus
from hinglish_search.annotate.pool import write_pool
from hinglish_search.annotate.store import Store
from hinglish_search.annotate.writing import add_query, sign_in
from hinglish_search.schema import Doc, read_jsonl, write_jsonl
from hinglish_search.testset import freeze_queries

# Every test document carries this, so one search of a response proves a leak.
LEAK_MARK = "wording-only-found-in-documents"


def make_doc(
    doc_id: str,
    title: str | None = None,
    text: str | None = None,
    domain: str = "tax",
    split: str = "train",
    group: str | None = None,
) -> Doc:
    return Doc(
        doc_id=doc_id,
        source_id="source",
        domain=domain,
        lang="en",
        title=title or f"Title of {doc_id}",
        text=text or f"Body of {doc_id} with {LEAK_MARK}.",
        url=f"https://example.gov.in/{doc_id}",
        group_id=group or doc_id,
        split=split,
    )


class FakeRetriever:
    """Returns set rankings and records how it was called."""

    def __init__(self, name: str, rankings: dict[str, list[str]] | None = None) -> None:
        self.name = name
        self.rankings = rankings or {}
        self.indexed: list[Doc] = []
        self.depths: list[int] = []

    def index(self, docs) -> None:
        self.indexed = list(docs)

    def search(self, queries, k: int) -> list[list[str]]:
        self.depths.append(k)
        return [self.rankings.get(text, []) for text in queries]


def write_queries(store: Store, rows: dict[str, list[str]]) -> None:
    """Write each writer's queries through the real write path."""
    for writer, texts in rows.items():
        sign_in(store, writer, grant=True)
        for text in texts:
            add_query(store, writer, text)


@dataclass
class JudgingSet:
    """A frozen, pooled test set, ready for judges."""

    store: Store
    docs_path: Path
    corpus: Corpus


def judging_set(
    tmp_path: Path,
    pool: dict[str, list[str]],
    docs: list[Doc] | None = None,
    judges: tuple[str, ...] = ("anu", "bala", "chai"),
) -> JudgingSet:
    """Freeze one query per ``pool`` key and pool the documents listed for it."""
    store = Store(tmp_path / "set")
    docs_path = tmp_path / "docs.jsonl"
    doc_ids = sorted({doc_id for doc_ids in pool.values() for doc_id in doc_ids})
    write_jsonl(docs_path, docs or [make_doc(doc_id) for doc_id in doc_ids])

    write_queries(store, {"writer-one": list(pool)})
    for judge in judges:
        sign_in(store, judge, grant=True)
    freeze_queries("v1.0", store.directory)
    write_pool(store, [FakeRetriever("fake", pool)], ["fake"], docs_path)
    return JudgingSet(store, docs_path, Corpus(read_jsonl(docs_path, Doc)))
