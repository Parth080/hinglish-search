"""Query sets: the queries, their judgments and the documents they search.

A query set is a directory holding ``queries.jsonl`` and ``qrels.jsonl``. It may
also hold ``docs.jsonl``, for a set with its own documents, and
``no_answer.jsonl``, for queries the corpus cannot answer. A set without
``docs.jsonl`` searches the main corpus.

Loading fails loudly on a broken set. A judgment for a missing document, or a
query with no answer, would otherwise change a score without anyone noticing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from hinglish_search.paths import DOCS_PATH
from hinglish_search.schema import Doc, Qrel, Query, read_jsonl
from hinglish_search.testset import NO_ANSWER_NAME, QRELS_NAME, QUERIES_NAME, validate_testset

DOCS_NAME = "docs.jsonl"


@dataclass(frozen=True)
class QuerySet:
    """One evaluation task. ``judgments`` maps query id to doc id to relevance.

    Zero relevance stays in ``judgments``: it means someone checked the document
    and it does not answer, which is how ``unjudged@10`` tells checked from unseen.
    """

    name: str
    path: Path
    queries: list[Query]
    judgments: dict[str, dict[str, int]]
    docs: list[Doc]
    docs_path: Path = DOCS_PATH
    split: str | None = None
    no_answer: list[Query] = field(default_factory=list)

    @property
    def doc_groups(self) -> dict[str, str]:
        """Each document's answer group. An ungrouped document is its own group."""
        return {doc.doc_id: doc.group_id or doc.doc_id for doc in self.docs}

    @property
    def qrels(self) -> list[Qrel]:
        """The judgments as rows, the shape ``testset`` takes."""
        return [
            Qrel(query_id=query_id, doc_id=doc_id, relevance=relevance)
            for query_id, judged in self.judgments.items()
            for doc_id, relevance in judged.items()
        ]


def load_query_set(directory: str | Path, split: str | None = None) -> QuerySet:
    """Load a query set, optionally keeping only its ``dev`` or ``test`` queries.

    A filtered set takes its split into its name, so dev and test results never
    land in the same folder. No-answer queries usually carry no split, because
    judging is what found them, so only those marked for another split are dropped.
    """
    path = Path(directory)
    own_docs = path / DOCS_NAME
    docs_path = own_docs if own_docs.exists() else DOCS_PATH

    queries = read_jsonl(path / QUERIES_NAME, Query)
    qrels = read_jsonl(path / QRELS_NAME, Qrel)
    docs = read_jsonl(docs_path, Doc)
    no_answer_path = path / NO_ANSWER_NAME
    no_answer = read_jsonl(no_answer_path, Query) if no_answer_path.exists() else []

    problems = validate_testset(queries, qrels, docs)
    if problems:
        raise ValueError(f"{path}: {len(problems)} problems, first few: {problems[:5]}")

    name = path.resolve().name
    if split is not None:
        name = f"{name}-{split}"
        queries = [query for query in queries if query.split == split]
        no_answer = [query for query in no_answer if query.split in (None, split)]
        if not queries:
            raise ValueError(f"{path} has no {split} queries")

    kept = {query.query_id for query in queries}
    judgments: dict[str, dict[str, int]] = {}
    for qrel in qrels:
        if qrel.query_id in kept:
            judgments.setdefault(qrel.query_id, {})[qrel.doc_id] = qrel.relevance

    return QuerySet(
        name=name,
        path=path,
        queries=queries,
        judgments=judgments,
        docs=docs,
        docs_path=docs_path,
        split=split,
        no_answer=no_answer,
    )
