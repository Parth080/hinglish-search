"""Which query sets may steer training, and how a model is scored on them.

Every training decision is made on dev, never on test. Scoring on test after each
run would tune the model to it, and then the test score proves nothing. So this
module is the only door from training to the evaluation code, and it refuses any
query set that holds a test-split query.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from hinglish_search.eval.querysets import QuerySet, load_query_set
from hinglish_search.eval.retrievers import EmbeddingRetriever
from hinglish_search.eval.runner import evaluate
from hinglish_search.metrics import METRIC_NAMES
from hinglish_search.paths import PROXY_DIR, TESTSET_DIR
from hinglish_search.schema import Query, read_jsonl
from hinglish_search.testset import QRELS_NAME, QUERIES_NAME
from hinglish_search.train.config import Prompts
from hinglish_search.train.safety import check_embeddings


class ModelRetriever(EmbeddingRetriever):
    """Searches with a model held in memory, so scoring needs no save and reload.

    It inherits ranking and tie-breaking from the benchmark, so a model is chosen
    by the same rules it is later judged by. The vector cache must be thrown away
    after each use: this model's weights change, and its name does not prove that.
    """

    def __init__(
        self,
        model: SentenceTransformer,
        name: str,
        prompts: Prompts,
        batch_size: int,
        cache_dir: Path,
    ) -> None:
        super().__init__(name, prompts.query, prompts.document, cache_dir)
        self._model = model
        self._batch_size = batch_size

    def _encode(self, texts: Sequence[str], prompt: str) -> np.ndarray:
        vectors = self._model.encode(
            list(texts),
            prompt=prompt,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        check_embeddings(vectors, self.name)
        return vectors

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, self.query_prompt)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, self.document_prompt)

    def cache_identity(self) -> dict[str, Any]:
        return {"model": self.name}


def require_no_test_queries(query_set: QuerySet) -> QuerySet:
    """Return the set unchanged, or raise if any of it comes from the test split.

    Judgments are checked too. A judged query missing from the set's own query
    list has lost its split, so it cannot be shown to be safe.
    """
    every_query = [*query_set.queries, *query_set.no_answer]
    leaked = sorted(query.query_id for query in every_query if query.split == "test")
    leaked += sorted(set(query_set.judgments) - {query.query_id for query in query_set.queries})
    if leaked:
        raise ValueError(
            f"training may not read {query_set.name}: {len(leaked)} test-split or unlisted "
            f"queries, first few: {leaked[:5]}"
        )
    return query_set


def _splits(directory: Path) -> set[str | None]:
    """The query splits in a folder, or an empty set if it holds no query set."""
    if not (directory / QUERIES_NAME).exists() or not (directory / QRELS_NAME).exists():
        return set()
    return {query.split for query in read_jsonl(directory / QUERIES_NAME, Query)}


def selection_sets(testset_dir: Path = TESTSET_DIR, proxy_dir: Path = PROXY_DIR) -> list[QuerySet]:
    """The sets a training decision may look at: official dev if it exists, else proxies.

    Proxy sets are split as well, so only their dev queries are read. A proxy with
    no splits at all is read whole. An official set with no dev is not used, because
    splits arrive at the judgment freeze, and before that no query is safe to tune on.
    """
    testset_dir, proxy_dir = Path(testset_dir), Path(proxy_dir)
    if "dev" in _splits(testset_dir):
        return [require_no_test_queries(load_query_set(testset_dir, split="dev"))]

    chosen: list[QuerySet] = []
    for directory in sorted(proxy_dir.iterdir()) if proxy_dir.is_dir() else ():
        splits = _splits(directory)
        if "dev" in splits:
            chosen.append(load_query_set(directory, split="dev"))
        elif splits == {None}:
            chosen.append(load_query_set(directory))
    return [require_no_test_queries(query_set) for query_set in chosen]


def score_model(
    model: SentenceTransformer,
    name: str,
    prompts: Prompts,
    query_sets: Sequence[QuerySet],
    batch_size: int,
) -> dict[str, dict[str, Any]]:
    """Evaluate a model on each query set, keyed by set name."""
    with tempfile.TemporaryDirectory() as cache_dir:
        retriever = ModelRetriever(model, name, prompts, batch_size, Path(cache_dir))
        return {
            query_set.name: evaluate(retriever, require_no_test_queries(query_set))
            for query_set in query_sets
        }


def selection_score(results: Mapping[str, Mapping[str, Any]], metric: str) -> float:
    """One number for choosing between models: the metric averaged over the sets."""
    return float(np.mean([result["overall"][metric]["mean"] for result in results.values()]))


def _means(block: Mapping[str, Any]) -> dict[str, Any]:
    """A result block without its intervals. An empty view holds only ``n``."""
    return {"n": block["n"]} | {name: block[name]["mean"] for name in METRIC_NAMES if name in block}


def summarize(results: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """What the run log keeps from each result, leaving out the per-query rows.

    The stamp stays with the numbers, so a log line never reads as a benchmark result.
    """
    return {
        name: {
            "stamp": result["stamp"],
            "overall": _means(result["overall"]),
            "en": _means(result["language"]["en"]),
            "hi": _means(result["language"]["hi"]),
        }
        for name, result in results.items()
    }
