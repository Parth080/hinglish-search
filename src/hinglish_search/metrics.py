"""Retrieval metrics. Pure functions with no model code, so they are easy to verify.

Scoring happens on answer groups, not raw documents. If two documents are
near-duplicates or translations of each other, they share a ``group_id`` and
count as one answer: a ranking gets no extra credit for returning both, and no
penalty for returning the copy that the annotator did not click.

Definitions, all per query at cutoff ``k``:

* ``top1``: 1 if the first result is correct. With ``mrr`` this is the headline,
  because in pilots ``hit`` at 10 saturated near 1.0 and could not show a gain.
* ``hit``: 1 if any correct group is in the top k: "is a right document in the
  top 10?" Easy to explain, but secondary for the reason above.
* ``recall``: share of the correct groups that are in the top k.
* ``mrr``: 1 / rank of the first correct group, or 0 if none is in the top k.
* ``ndcg``: graded gain (2^rel - 1) with a log2 discount, over the ideal order.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np

METRIC_NAMES = ("top1", "hit", "recall", "mrr", "ndcg")

Ranking = Mapping[str, Sequence[str]]  # query_id -> doc ids, best first
Judgments = Mapping[str, Mapping[str, int]]  # query_id -> doc_id -> relevance


@dataclass(frozen=True)
class QueryScore:
    top1: float
    hit: float
    recall: float
    mrr: float
    ndcg: float


def collapse_ranking(ranking: Sequence[str], doc_groups: Mapping[str, str]) -> list[str]:
    """Replace doc ids with group ids, keeping each group's best position."""
    seen: set[str] = set()
    collapsed: list[str] = []
    for doc_id in ranking:
        group = doc_groups.get(doc_id, doc_id)
        if group not in seen:
            seen.add(group)
            collapsed.append(group)
    return collapsed


def collapse_judgments(
    judgments: Mapping[str, int], doc_groups: Mapping[str, str]
) -> dict[str, int]:
    """Judgments per group. A group takes its strongest judgment."""
    grouped: dict[str, int] = {}
    for doc_id, relevance in judgments.items():
        if relevance <= 0:
            continue
        group = doc_groups.get(doc_id, doc_id)
        grouped[group] = max(grouped.get(group, 0), relevance)
    return grouped


def score_query(ranking: Sequence[str], gold: Mapping[str, int], k: int = 10) -> QueryScore:
    """Score one ranking of group ids against that query's gold groups."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not gold:
        raise ValueError("a query needs at least one relevant document to be scored")

    top = list(ranking[:k])
    found = [item for item in top if item in gold]
    hit = 1.0 if found else 0.0
    top1 = 1.0 if top and top[0] in gold else 0.0
    recall = len(set(found)) / len(gold)

    mrr = 0.0
    for rank, item in enumerate(top, start=1):
        if item in gold:
            mrr = 1.0 / rank
            break

    dcg = sum(
        (2 ** gold[item] - 1) / math.log2(rank + 1)
        for rank, item in enumerate(top, start=1)
        if item in gold
    )
    ideal_gains = sorted((2**rel - 1 for rel in gold.values()), reverse=True)[:k]
    ideal = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(ideal_gains, start=1))
    ndcg = dcg / ideal if ideal > 0 else 0.0

    return QueryScore(top1=top1, hit=hit, recall=recall, mrr=mrr, ndcg=ndcg)


def score_run(
    run: Ranking,
    judgments: Judgments,
    doc_groups: Mapping[str, str] | None = None,
    k: int = 10,
) -> dict[str, QueryScore]:
    """Score a whole run. A judged query missing from the run is an error.

    A missing query would otherwise vanish from the average and flatter the
    model, so it fails loudly instead.
    """
    groups = doc_groups or {}
    missing = sorted(set(judgments) - set(run))
    if missing:
        raise ValueError(f"run has no results for {len(missing)} judged queries: {missing[:5]}")

    scores: dict[str, QueryScore] = {}
    for query_id, query_judgments in judgments.items():
        gold = collapse_judgments(query_judgments, groups)
        if not gold:
            raise ValueError(f"query {query_id} has no positive judgment")
        scores[query_id] = score_query(collapse_ranking(run[query_id], groups), gold, k=k)
    return scores


def unjudged_at_k(
    run: Ranking,
    judgments: Judgments,
    doc_groups: Mapping[str, str] | None = None,
    k: int = 10,
) -> float:
    """Share of top-k results that nobody judged, in either direction.

    A high value warns that a score is unreliable: unjudged documents count as
    wrong, which punishes a new model for finding answers the pool never saw.
    """
    groups = doc_groups or {}
    shown = unjudged = 0
    for query_id, query_judgments in judgments.items():
        judged = {groups.get(doc_id, doc_id) for doc_id in query_judgments}
        top = collapse_ranking(run[query_id], groups)[:k]
        shown += len(top)
        unjudged += sum(item not in judged for item in top)
    return unjudged / shown if shown else float("nan")


def mean_scores(scores: Mapping[str, QueryScore]) -> dict[str, float]:
    """Mean of each metric, plus the number of queries averaged."""
    if not scores:
        return {name: float("nan") for name in METRIC_NAMES} | {"n": 0}
    values = [asdict(score) for score in scores.values()]
    means: dict[str, float] = {
        name: float(np.mean([value[name] for value in values])) for name in METRIC_NAMES
    }
    means["n"] = len(values)
    return means


def scores_by_tag(
    scores: Mapping[str, QueryScore], tags: Mapping[str, Sequence[str]]
) -> dict[str, dict[str, float]]:
    """Mean metrics for each tag. A query with several tags counts in each."""
    buckets: dict[str, dict[str, QueryScore]] = {}
    for query_id, score in scores.items():
        for tag in tags.get(query_id, ()):
            buckets.setdefault(tag, {})[query_id] = score
    return {tag: mean_scores(bucket) for tag, bucket in sorted(buckets.items())}


def bootstrap_ci(
    values: Sequence[float],
    confidence: float = 0.95,
    samples: int = 10_000,
    seed: int = 13,
) -> tuple[float, float]:
    """Percentile bootstrap interval for a mean, resampling queries."""
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, data.size, size=(samples, data.size))
    means = data[indices].mean(axis=1)
    tail = (1.0 - confidence) / 2.0 * 100.0
    low, high = np.percentile(means, [tail, 100.0 - tail])
    return (float(low), float(high))


def paired_bootstrap(
    model: Sequence[float],
    baseline: Sequence[float],
    confidence: float = 0.95,
    samples: int = 10_000,
    seed: int = 13,
) -> dict[str, float]:
    """Compare two systems on the same queries.

    Resamples queries, keeping each pair together, so a real gain is not hidden
    by how much queries differ from each other. ``p_two_sided`` is the share of
    resamples on the far side of zero, doubled. It is never reported as 0: with
    N resamples the smallest honest value is about 2/N.
    """
    first = np.asarray(model, dtype=float)
    second = np.asarray(baseline, dtype=float)
    if first.size != second.size:
        raise ValueError("paired comparison needs the same queries on both sides")
    if first.size == 0:
        raise ValueError("paired comparison needs at least one query")

    differences = first - second
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, differences.size, size=(samples, differences.size))
    means = differences[indices].mean(axis=1)
    tail = (1.0 - confidence) / 2.0 * 100.0
    low, high = np.percentile(means, [tail, 100.0 - tail])

    below = float((means <= 0).sum() + 1) / (samples + 1)
    above = float((means >= 0).sum() + 1) / (samples + 1)
    return {
        "mean_diff": float(differences.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "p_two_sided": min(1.0, 2.0 * min(below, above)),
    }
