"""Build training rows from clean queries and the corpus.

A row is a query, its document and the hard negatives mined for it. Three rules
protect what goes into a model that will be distributed, and code enforces them:

* Rankings come only from BM25 and open-weight models. API rankings must not feed
  a distributed model, so a spec not marked open-weight is refused before anything
  is built from it.
* Only ``split == "train"`` documents are mined, and a row that touches any other
  document is refused. Held-out documents are what prove the model generalizes.
* No document from the positive's answer group becomes a negative. A translation
  or near-copy is the same answer, so calling it wrong would teach a falsehood.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import typer
from pydantic import BaseModel, ConfigDict

from hinglish_search.eval.retrievers import build_retriever
from hinglish_search.eval.specs import API_KINDS, get_spec
from hinglish_search.paths import DOCS_PATH, TRAIN_DIR
from hinglish_search.schema import Doc, TrainQuery, doc_to_text, read_jsonl, write_jsonl
from hinglish_search.train.config import TRAIN_CONFIG_PATH, TrainConfig, load_train_config

CLEAN_PATH = TRAIN_DIR / "clean.jsonl"
ROWS_PATH = TRAIN_DIR / "rows.jsonl"
RRF_CONSTANT = 60  # the usual reciprocal rank fusion constant; damps the very top ranks


class TrainRow(BaseModel):
    """One training example. Text is stored without prompts; the trainer adds them."""

    model_config = ConfigDict(extra="forbid")

    anchor: str
    positive: str
    doc_id: str
    group_id: str
    negatives: list[str]
    negative_doc_ids: list[str]
    negative_group_ids: list[str]


def require_open_weight(spec: Mapping[str, Any]) -> None:
    """Refuse a spec unless it says ``open_weight: true`` and is not an API.

    A missing flag is refused, not assumed open, because one forgotten line must
    not let API rankings into training. An API kind is refused whatever its flag
    says, so a hand-built spec cannot talk its way past the rule.
    """
    if spec.get("open_weight") is not True or spec.get("kind") in API_KINDS:
        raise ValueError(
            f"{spec.get('name')} is not open-weight. Hard negatives may come only from "
            "BM25 and open-weight models, because API rankings must not feed a distributed model."
        )


def _group(doc: Doc) -> str:
    return doc.group_id or doc.doc_id


def _mine(
    spec: Mapping[str, Any], train_docs: Sequence[Doc], texts: Sequence[str], depth: int
) -> list[list[str]]:
    """One miner's ranking for every query, over training documents only."""
    retriever = build_retriever(dict(spec))
    retriever.index(train_docs)
    rankings = retriever.search(texts, depth)

    allowed = {doc.doc_id for doc in train_docs}
    strays = sorted({doc_id for ranking in rankings for doc_id in ranking} - allowed)
    if strays:
        raise ValueError(
            f"{spec.get('name')} ranked {len(strays)} documents outside split=train: {strays[:5]}"
        )
    return rankings


def fuse_rankings(rankings: Sequence[Sequence[str]]) -> list[str]:
    """Merge one query's rankings by reciprocal rank, giving each miner an equal say."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (RRF_CONSTANT + rank)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


def pick_negatives(
    ranked: Sequence[str],
    positive_group: str,
    group_of: Mapping[str, str],
    count: int,
    rng: random.Random,
) -> tuple[list[str], int]:
    """The best-ranked documents outside the answer group, and how many were random.

    Every row needs the same number of negatives, because the loss reads them as
    columns. BM25 finds nothing for a query that shares no word with any document,
    which is common in Roman Hindi. A random training document fills such a gap.
    It is an honest negative, only an easy one.
    """
    chosen = [doc_id for doc_id in ranked if group_of[doc_id] != positive_group][:count]
    missing = count - len(chosen)
    if missing:
        taken = set(chosen)
        spare = [
            doc_id
            for doc_id, group in group_of.items()
            if group != positive_group and doc_id not in taken
        ]
        if len(spare) < missing:
            raise ValueError(f"too few training documents outside answer group {positive_group}")
        chosen += rng.sample(spare, missing)
    return chosen, missing


def check_rows(rows: Sequence[TrainRow], docs: Sequence[Doc]) -> None:
    """Refuse rows that break the training rules, whoever built them.

    This runs on the way out of ``build_rows`` and again before training, because
    the corpus can be rebuilt between the two and move a document out of train.
    """
    by_id = {doc.doc_id: doc for doc in docs}
    problems: list[str] = []
    for row in rows:
        doc = by_id.get(row.doc_id)
        if doc is None:
            problems.append(f"unknown document: {row.doc_id}")
            continue
        if doc.split != "train":
            problems.append(f"document is not split=train: {row.doc_id} is {doc.split}")
        if row.positive != doc_to_text(doc):
            problems.append(f"positive text does not match the corpus: {row.doc_id}")
        for doc_id in row.negative_doc_ids:
            negative = by_id.get(doc_id)
            if negative is None:
                problems.append(f"unknown negative: {doc_id}")
            elif negative.split != "train":
                problems.append(f"negative is not split=train: {doc_id} is {negative.split}")
            elif _group(negative) == _group(doc):
                problems.append(f"negative shares an answer group: {doc_id} for {row.doc_id}")
    if len({len(row.negatives) for row in rows}) > 1:
        problems.append("rows have different numbers of negatives")
    if problems:
        raise ValueError(f"{len(problems)} problems in training rows, first few: {problems[:5]}")


def build_rows(
    queries: Sequence[TrainQuery],
    docs: Sequence[Doc],
    miners: Sequence[Mapping[str, Any]],
    per_query: int,
    depth: int,
    seed: int,
) -> tuple[list[TrainRow], dict[str, int]]:
    """Pair each query with its document and mine its hard negatives."""
    if not queries:
        raise ValueError("no training queries")
    for spec in miners:
        require_open_weight(spec)

    by_id = {doc.doc_id: doc for doc in docs}
    refused = sorted(
        {
            query.doc_id
            for query in queries
            if query.doc_id not in by_id or by_id[query.doc_id].split != "train"
        }
    )
    if refused:
        raise ValueError(
            f"{len(refused)} documents behind training queries are not split=train: {refused[:5]}"
        )

    train_docs = [doc for doc in docs if doc.split == "train"]
    texts = [query.text for query in queries]
    per_miner = [_mine(spec, train_docs, texts, depth) for spec in miners]
    group_of = {doc.doc_id: _group(doc) for doc in train_docs}

    rng = random.Random(seed)
    rows: list[TrainRow] = []
    random_negatives = 0
    for index, query in enumerate(queries):
        doc = by_id[query.doc_id]
        ranked = fuse_rankings([rankings[index] for rankings in per_miner])
        negatives, filled = pick_negatives(ranked, _group(doc), group_of, per_query, rng)
        random_negatives += filled
        rows.append(
            TrainRow(
                anchor=query.text,
                positive=doc_to_text(doc),
                doc_id=doc.doc_id,
                group_id=_group(doc),
                negatives=[doc_to_text(by_id[doc_id]) for doc_id in negatives],
                negative_doc_ids=negatives,
                negative_group_ids=[group_of[doc_id] for doc_id in negatives],
            )
        )

    check_rows(rows, docs)
    report = {
        "rows": len(rows),
        "documents": len({row.doc_id for row in rows}),
        "mined_negatives": len(rows) * per_query - random_negatives,
        "random_negatives": random_negatives,
    }
    return rows, report


def prepare(
    config: TrainConfig,
    clean_path: Path = CLEAN_PATH,
    docs_path: Path = DOCS_PATH,
    rows_path: Path = ROWS_PATH,
) -> dict[str, int]:
    """Read clean queries and the corpus, then write the training rows."""
    settings = config.hard_negatives
    rows, report = build_rows(
        read_jsonl(clean_path, TrainQuery),
        read_jsonl(docs_path, Doc),
        [get_spec(name) for name in settings.miners],
        settings.per_query,
        settings.depth,
        config.seed,
    )
    write_jsonl(rows_path, rows)
    return report


app = typer.Typer(add_completion=False)


@app.command()
def main(config: Path = TRAIN_CONFIG_PATH) -> None:
    """Write data/train/rows.jsonl."""
    print(prepare(load_train_config(config)))


if __name__ == "__main__":
    app()
