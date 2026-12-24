"""Score one retriever on one query set, and record what the report needs.

``evaluate`` searches once, deep enough for every view of the results, and returns
a JSON-able dict:

* ``overall``: mean, 95% interval and ``n`` for each metric, plus ``unjudged_at_k``.
  Other blocks share this shape.
* ``per_query``: one row per query, for paired tests.
* ``slices``: by tag, gold domain, gold document split and writer. A query with
  several labels counts under each. Domain slices are directional only.
* ``headline``: the pre-registered slice, when the set has one.
* ``language``: EN-only and HI-only views.
* ``no_answer``: the false-answer rate at a threshold fixed on dev.
* ``stamp``: the gate's verdict, which decides what the numbers may be called.

Answer groups give each language copy the same credit, so a model weak on Hindi
could hide behind an English twin. The language views take that away: the ranking
keeps only documents in that language, and the query counts only if one of its
gold groups can still be found there.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, get_args

import numpy as np

from hinglish_search.eval.querysets import QuerySet, load_query_set
from hinglish_search.eval.retrievers import Retriever, Unavailable, build_retriever
from hinglish_search.eval.specs import get_spec, load_specs
from hinglish_search.metrics import (
    METRIC_NAMES,
    QueryScore,
    bootstrap_ci,
    collapse_ranking,
    mean_scores,
    score_run,
    unjudged_at_k,
)
from hinglish_search.paths import RESULTS
from hinglish_search.schema import Language, Query, read_jsonl
from hinglish_search.testset import QUERIES_NAME, check_gate, heldout_test_query_ids

logger = logging.getLogger(__name__)

DEFAULT_K = 10
DEFAULT_DEPTH = 200  # a language view filters this ranking, so it must run deep
ANSWER_KEEP_RATE = 0.95  # the share of right dev answers a threshold must keep
DOC_SPLIT_LABELS = {"train": "seen", "heldout": "heldout", "heldout_source": "heldout_source"}


def file_sha256(path: Path) -> str:
    """The hash of a file, in the same form the freeze manifest stores."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _summary(scores: Mapping[str, QueryScore]) -> dict[str, Any]:
    """Mean and 95% interval of each metric. An empty view holds only ``n``."""
    if not scores:
        return {"n": 0}
    means = mean_scores(scores)
    block: dict[str, Any] = {"n": len(scores)}
    for name in METRIC_NAMES:
        low, high = bootstrap_ci([getattr(score, name) for score in scores.values()])
        block[name] = {"mean": means[name], "ci_low": low, "ci_high": high}
    return block


def _subset(scores: Mapping[str, QueryScore], query_ids: Iterable[str]) -> dict[str, QueryScore]:
    return {query_id: scores[query_id] for query_id in sorted(query_ids)}


def _per_query(scores: Mapping[str, QueryScore]) -> dict[str, dict[str, float]]:
    return {query_id: asdict(score) for query_id, score in scores.items()}


def _unjudged(
    run: Mapping[str, Sequence[str]],
    judgments: Mapping[str, Mapping[str, int]],
    groups: Mapping[str, str],
    k: int,
) -> float | None:
    """Share of shown results nobody judged. None when nothing was shown at all."""
    share = unjudged_at_k(run, judgments, groups, k)
    return None if math.isnan(share) else share


def _members(pairs: Iterable[tuple[str, str]]) -> dict[str, set[str]]:
    """Turn ``(label, query_id)`` pairs into the query ids under each label."""
    members: dict[str, set[str]] = {}
    for label, query_id in pairs:
        members.setdefault(label, set()).add(query_id)
    return members


def _slices(query_set: QuerySet, scores: Mapping[str, QueryScore]) -> dict[str, dict[str, Any]]:
    docs = {doc.doc_id: doc for doc in query_set.docs}
    gold = [
        (query_id, docs[doc_id])
        for query_id, judged in query_set.judgments.items()
        for doc_id, relevance in judged.items()
        if relevance > 0
    ]
    queries = query_set.queries
    labelled = {
        "tag": _members((tag, query.query_id) for query in queries for tag in query.tags),
        "domain": _members((doc.domain, query_id) for query_id, doc in gold),
        # A set with its own documents may have no split, and then has no such slice.
        "doc_split": _members(
            (DOC_SPLIT_LABELS[doc.split], query_id) for query_id, doc in gold if doc.split
        ),
        "writer": _members((query.author or "unknown", query.query_id) for query in queries),
    }
    return {
        kind: {label: _summary(_subset(scores, ids)) for label, ids in sorted(members.items())}
        for kind, members in labelled.items()
    }


def _headline(
    run: Mapping[str, Sequence[str]],
    query_set: QuerySet,
    scores: Mapping[str, QueryScore],
    k: int,
) -> dict[str, Any] | None:
    """The pre-registered slice: test queries with an answer on a held-out document."""
    query_ids = sorted(heldout_test_query_ids(query_set.queries, query_set.qrels, query_set.docs))
    if not query_ids:
        return None
    judgments = {query_id: query_set.judgments[query_id] for query_id in query_ids}
    return _summary(_subset(scores, query_ids)) | {
        "query_ids": query_ids,
        "unjudged_at_k": _unjudged(run, judgments, query_set.doc_groups, k),
    }


def _language_view(
    run: Mapping[str, Sequence[str]], query_set: QuerySet, lang: str, k: int
) -> dict[str, Any]:
    """Score as if the index held only documents in one language.

    A gold group with no document in this language cannot be found here, so it
    leaves the query's judgments. It would otherwise count as a miss nobody could fix.
    """
    groups = query_set.doc_groups
    in_language = [doc for doc in query_set.docs if doc.lang == lang]
    doc_ids = {doc.doc_id for doc in in_language}
    findable = {groups[doc_id] for doc_id in doc_ids}

    judgments: dict[str, dict[str, int]] = {}
    for query_id, judged in query_set.judgments.items():
        kept = {doc_id: rel for doc_id, rel in judged.items() if groups[doc_id] in findable}
        if any(relevance > 0 for relevance in kept.values()):
            judgments[query_id] = kept

    restricted = {
        query_id: [doc_id for doc_id in run[query_id] if doc_id in doc_ids]
        for query_id in judgments
    }
    scores = score_run(restricted, judgments, groups, k)
    return _summary(scores) | {
        "per_query": _per_query(scores),
        "unjudged_at_k": _unjudged(restricted, judgments, groups, k),
        # Fewer than k answers after filtering means the depth ran out or nothing matched.
        "short_rankings": sum(
            len(collapse_ranking(ranking, groups)) < k for ranking in restricted.values()
        ),
        "index_domains": dict(sorted(Counter(doc.domain for doc in in_language).items())),
    }


def fix_threshold(
    retriever: Retriever, dev_set: QuerySet, keep: float = ANSWER_KEEP_RATE
) -> float | None:
    """Fix the score below which a system stays silent, using dev queries only.

    The threshold is the score that ``keep`` of the queries it ranks correctly
    still reach. That puts every system at the same share of right answers kept,
    so their false-answer rates can be compared. No-answer queries play no part
    in choosing it, so their rate stays an unseen measure.

    Returns None if the system has no usable score or no right dev answer.
    """
    if dev_set.split != "dev":
        raise ValueError("a threshold may only be fixed on the dev split")
    retriever.index(dev_set.docs)
    texts = [query.text for query in dev_set.queries]
    top = retriever.top_scores(texts)
    if top is None:
        return None
    query_ids = [query.query_id for query in dev_set.queries]
    run = dict(zip(query_ids, retriever.search(texts, 1), strict=True))
    scores = score_run(run, dev_set.judgments, dev_set.doc_groups, k=1)
    right = [
        value
        for query_id, value in zip(query_ids, top, strict=True)
        if scores[query_id].top1 == 1.0
    ]
    if not right:
        return None
    # Rounded, because a float like 0.95 * 60 can land just above a whole number.
    kept = math.ceil(round(keep * len(right), 6))
    return float(sorted(right, reverse=True)[kept - 1])


def _no_answer_block(
    retriever: Retriever,
    query_set: QuerySet,
    scores: Mapping[str, QueryScore],
    threshold: float | None,
) -> dict[str, Any] | None:
    """False answers on unanswerable queries, beside right answers kept.

    One number alone could be gamed: a high enough threshold gives no false answers
    because it gives no answers.
    """
    if not query_set.no_answer:
        return None
    block: dict[str, Any] = {"n": len(query_set.no_answer), "threshold": threshold}
    if threshold is None:
        return block

    top = retriever.top_scores([query.text for query in query_set.no_answer])
    if top is None:
        return block | {"threshold": None}
    false_answers = [float(value >= threshold) for value in top]
    low, high = bootstrap_ci(false_answers)

    answerable = retriever.top_scores([query.text for query in query_set.queries])
    kept = [
        scores[query.query_id].top1 == 1.0 and value >= threshold
        for query, value in zip(query_set.queries, answerable, strict=True)
    ]
    return block | {
        "false_answer_rate": float(np.mean(false_answers)),
        "ci_low": low,
        "ci_high": high,
        "right_answers_kept": float(np.mean(kept)),
    }


def evaluate(
    retriever: Retriever,
    query_set: QuerySet,
    k: int = DEFAULT_K,
    depth: int = DEFAULT_DEPTH,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Index, search and score. See the module docstring for the result's shape."""
    if depth < k:
        raise ValueError(f"depth {depth} is below k {k}")

    retriever.index(query_set.docs)
    query_ids = [query.query_id for query in query_set.queries]
    rankings = retriever.search([query.text for query in query_set.queries], depth)
    run = dict(zip(query_ids, rankings, strict=True))

    groups = query_set.doc_groups
    scores = score_run(run, query_set.judgments, groups, k)
    gate = check_gate(query_set.path, query_set.docs_path)
    spec = retriever.spec or {}

    return {
        "set": query_set.name,
        "split": query_set.split,
        "retriever": retriever.name,
        "spec": spec,
        # Unknown systems count as closed, so one can never pass as the open baseline.
        "open_weight": spec.get("open_weight", False),
        "baseline": spec.get("baseline", True),
        "stamp": gate.stamp,
        "publishable": gate.publishable,
        "corpus_sha256": file_sha256(query_set.docs_path),
        "k": k,
        "depth": depth,
        "truncated_documents": retriever.truncated_documents,
        "overall": _summary(scores)
        | {"unjudged_at_k": _unjudged(run, query_set.judgments, groups, k)},
        "per_query": _per_query(scores),
        "slices": _slices(query_set, scores),
        "headline": _headline(run, query_set, scores, k),
        "language": {lang: _language_view(run, query_set, lang, k) for lang in get_args(Language)},
        "no_answer": _no_answer_block(retriever, query_set, scores, threshold),
    }


def save_result(result: Mapping[str, Any], results_dir: Path = RESULTS) -> Path:
    """Write a result to ``results/<set>/<retriever>.json``."""
    path = Path(results_dir) / result["set"] / f"{result['retriever']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def _dev_threshold(retriever: Retriever, set_dir: Path) -> float | None:
    """The threshold from this set's dev queries, if it has any."""
    queries = read_jsonl(Path(set_dir) / QUERIES_NAME, Query)
    if not any(query.split == "dev" for query in queries):
        return None
    return fix_threshold(retriever, load_query_set(set_dir, split="dev"))


def run_spec(
    spec: dict[str, Any],
    set_dir: Path,
    split: str | None = None,
    results_dir: Path = RESULTS,
    k: int = DEFAULT_K,
    depth: int = DEFAULT_DEPTH,
) -> Path:
    """Build one system, score it on one set and save the result."""
    retriever = build_retriever(spec)
    query_set = load_query_set(set_dir, split=split)
    threshold = _dev_threshold(retriever, set_dir) if query_set.no_answer else None
    return save_result(evaluate(retriever, query_set, k, depth, threshold), results_dir)


def run_specs(
    set_dir: Path,
    names: Sequence[str] | None = None,
    split: str | None = None,
    results_dir: Path = RESULTS,
    baselines_only: bool = False,
) -> list[Path]:
    """Score the named systems, or every system when no names are given.

    A named system that cannot run is an error. In a run over everything, it is
    skipped with a warning, so a missing API key does not stop the open models.
    ``baselines_only`` leaves out specs marked ``baseline: false``, our trained models.
    """
    specs = load_specs() if names is None else [get_spec(name) for name in names]
    if baselines_only:
        specs = [spec for spec in specs if spec.get("baseline", True)]
    written: list[Path] = []
    for spec in specs:
        try:
            written.append(run_spec(spec, set_dir, split, results_dir))
        except Unavailable as error:
            if names is not None:
                raise
            logger.warning("skipped %s: %s", spec["name"], error)
        gc.collect()  # each model is large, and the next one needs the memory
    return written
