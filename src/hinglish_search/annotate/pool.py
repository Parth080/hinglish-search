"""Pooling: gather the documents people will judge, once the queries are frozen.

One person matching one query to one document leaves real answers unjudged, and
that punishes new models most. So each frozen query gets the union of the top
results from several systems, and every pooled document gets judged.

Judges must not learn which system found what. ``pool.jsonl`` has no field for it,
and each query's order comes from a hash of the query id and document id alone, so
neither the rank nor the retriever can shape it. The record of how the pool was
made names the systems as a group and never ties one to a document.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Sequence
from datetime import date
from pathlib import Path
from typing import Protocol

from hinglish_search.annotate.store import (
    POOL_META_NAME,
    POOL_NAME,
    QUERIES_FROZEN,
    PoolRow,
    StageError,
    Store,
)
from hinglish_search.paths import DOCS_PATH
from hinglish_search.schema import Doc, Query, read_jsonl

DEFAULT_RETRIEVERS = (
    "bm25-char",
    "intfloat/multilingual-e5-small",
    "BAAI/bge-m3",
    "google/embeddinggemma-2",
    "geevec-ai/geevec-embeddings-1.0-lite",  # co-finalist for the base model
)
POOL_DEPTH = 5
POOL_SALT = "hinglish-search-pool-v1"


class PoolingRetriever(Protocol):
    """The part of ``eval.retrievers.Retriever`` that pooling uses."""

    name: str

    def index(self, docs: Sequence[Doc]) -> None: ...

    def search(self, queries: Sequence[str], k: int) -> list[list[str]]: ...


def file_sha256(path: Path) -> str:
    """The same digest ``testset`` records for the corpus."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shuffled(query_id: str, doc_ids: Iterable[str]) -> list[str]:
    """Put a query's documents in a fixed order that says nothing about their source."""

    def order(doc_id: str) -> bytes:
        return hashlib.sha256(f"{POOL_SALT}:{query_id}:{doc_id}".encode()).digest()

    return sorted(set(doc_ids), key=order)


def pool_queries(
    queries: Sequence[Query],
    docs: Sequence[Doc],
    retrievers: Iterable[PoolingRetriever],
    depth: int = POOL_DEPTH,
) -> list[PoolRow]:
    """Union each query's top ``depth`` documents across every retriever.

    ``retrievers`` may be a generator, so that each model is built only when its
    turn comes and can be released before the next one loads.
    """
    known = {doc.doc_id for doc in docs}
    texts = [query.text for query in queries]
    found: dict[str, set[str]] = {query.query_id: set() for query in queries}

    for retriever in retrievers:
        retriever.index(docs)
        rankings = retriever.search(texts, depth)
        if len(rankings) != len(queries):
            raise ValueError(
                f"{retriever.name} returned {len(rankings)} rankings for {len(queries)} queries"
            )
        for query, ranking in zip(queries, rankings):
            top = ranking[:depth]
            unknown = sorted(set(top) - known)
            if unknown:
                raise ValueError(f"{retriever.name} returned unknown documents: {unknown[:5]}")
            found[query.query_id].update(top)
        del retriever  # let this model go before the generator builds the next one

    return [
        PoolRow(query_id=query.query_id, doc_ids=shuffled(query.query_id, found[query.query_id]))
        for query in queries
    ]


def _find_spec(specs: Sequence[dict], wanted: str) -> dict:
    for spec in specs:
        if wanted in (spec.get("name"), spec.get("model")):
            return spec
    known = sorted(str(spec.get("name")) for spec in specs)
    raise ValueError(f"no retriever named {wanted!r} in configs/models.yaml; found: {known}")


def configured_retrievers(names: Sequence[str]) -> Iterator[PoolingRetriever]:
    """Build each named retriever when asked, after checking all the names.

    A typo in the last name should fail now, not after four models have run.
    """
    # Imported here because the models need torch, and the app must start without it.
    from hinglish_search.eval.retrievers import build_retriever
    from hinglish_search.eval.specs import load_specs

    specs = load_specs()
    chosen = [_find_spec(specs, name) for name in names]
    for spec in chosen:
        yield build_retriever(spec)


def write_pool(
    store: Store,
    retrievers: Iterable[PoolingRetriever],
    names: Sequence[str],
    docs_path: Path = DOCS_PATH,
    depth: int = POOL_DEPTH,
    overwrite: bool = False,
) -> dict:
    """Pool the frozen queries and write ``pool.jsonl``. Returns the pool's record."""
    store.require_frozen_queries()
    if store.stage() != QUERIES_FROZEN:
        raise StageError("The judgments are frozen. The pool cannot change now.")
    if store.path(POOL_NAME).exists() and not overwrite:
        raise StageError("A pool already exists. Pass overwrite if you really mean to replace it.")
    if not Path(docs_path).exists():
        raise StageError(f"No corpus at {docs_path}. Build it first.")

    docs = read_jsonl(docs_path, Doc)
    rows = pool_queries(store.written(), docs, retrievers, depth)
    record = {
        "retrievers": list(names),
        "depth": depth,
        "salt": POOL_SALT,
        "pooled_on": date.today().isoformat(),
        "n_queries": len(rows),
        "n_pairs": sum(len(row.doc_ids) for row in rows),
        "corpus_sha256": file_sha256(docs_path),
    }
    with store.locked():
        store.path(POOL_META_NAME).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        store.replace(POOL_NAME, rows)
    return record
