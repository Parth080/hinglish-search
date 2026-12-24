"""Check that fine-tuning did not break what already worked.

Training on Hinglish can hurt other things without moving the Hinglish score, and
a pilot did lose Hindi quality this way. Two independent checks compare the base
model with the tuned one:

* English: sentence-transformers' NanoBEIR evaluator. It shares nothing with this
  project, and its judgments came from people.
* Hindi: the HI-only index in ``eval.runner``. It has to be HI-only, because answer
  groups credit either language copy, so a model that fails on Hindi documents
  would hide behind the English twin in a mixed index.

A drop beyond the tolerance is flagged, not fatal. Some loss may be a fair price
for a Hinglish gain, and that is a decision for a person looking at the numbers.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.evaluation import NanoBEIREvaluator

from hinglish_search.eval.querysets import QuerySet
from hinglish_search.seqlen import set_max_length
from hinglish_search.train.config import Prompts
from hinglish_search.train.selection import score_model

METRIC = "ndcg"


@dataclass(frozen=True)
class Check:
    """One before-and-after comparison on nDCG@10."""

    name: str
    before: float
    after: float
    tolerance: float

    @property
    def drop(self) -> float:
        return self.before - self.after

    @property
    def flagged(self) -> bool:
        return self.drop > self.tolerance


def english_evaluator(
    prompts: Prompts, dataset_names: Sequence[str] | None, batch_size: int
) -> NanoBEIREvaluator:
    """Build the evaluator. Doing this first downloads the data before training starts."""
    return NanoBEIREvaluator(
        dataset_names=list(dataset_names) if dataset_names else None,
        query_prompts=prompts.query,
        corpus_prompts=prompts.document,
        batch_size=batch_size,
        write_csv=False,
    )


@contextmanager
def capped_length(model: SentenceTransformer, length: int | None) -> Iterator[None]:
    """Cut texts to ``length`` tokens for the duration, then restore. None changes nothing."""
    if length is None:
        yield
        return
    original = model.max_seq_length
    set_max_length(model, min(original, length))
    try:
        yield
    finally:
        set_max_length(model, original)


def english_score(
    model: SentenceTransformer, evaluator: NanoBEIREvaluator, max_length: int | None = None
) -> float:
    """Mean nDCG@10 over the NanoBEIR datasets, texts cut to ``max_length`` tokens if set."""
    with capped_length(model, max_length):
        results = evaluator(model)
    return float(results[evaluator.primary_metric])


def hindi_score(
    model: SentenceTransformer,
    name: str,
    prompts: Prompts,
    query_sets: Sequence[QuerySet],
    batch_size: int,
) -> float | None:
    """Mean nDCG@10 on the HI-only index, or None if no set can measure it."""
    results = score_model(model, name, prompts, query_sets, batch_size)
    views = [result["language"]["hi"] for result in results.values()]
    scores = [view[METRIC]["mean"] for view in views if view["n"]]
    return float(np.mean(scores)) if scores else None


def check_regression(
    base: SentenceTransformer,
    tuned: SentenceTransformer,
    prompts: Prompts,
    query_sets: Sequence[QuerySet],
    evaluator: NanoBEIREvaluator,
    tolerance: float,
    batch_size: int,
    english_max_length: int | None = None,
) -> dict[str, Any]:
    """Score both models on both checks and report what dropped.

    ``english_max_length`` cuts NanoBEIR texts for both models alike. At the full serving
    length its longest documents ran a 16 GB T4 out of memory.
    """
    english_before = english_score(base, evaluator, english_max_length)
    english_after = english_score(tuned, evaluator, english_max_length)
    checks = [Check("english_nanobeir", english_before, english_after, tolerance)]
    unmeasured: list[str] = []
    hindi_before = hindi_score(base, "base", prompts, query_sets, batch_size)
    hindi_after = hindi_score(tuned, "tuned", prompts, query_sets, batch_size)
    if hindi_before is None or hindi_after is None:
        unmeasured.append("hindi_hi_only")
    else:
        checks.append(Check("hindi_hi_only", hindi_before, hindi_after, tolerance))

    return {
        "metric": "ndcg@10",
        "tolerance": tolerance,
        "english_max_length": english_max_length,
        "checks": [asdict(check) | {"drop": check.drop} for check in checks],
        "flagged": [check.name for check in checks if check.flagged],
        "unmeasured": unmeasured,
    }
