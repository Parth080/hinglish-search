"""How far two people agree, which says how much to trust one person's judgments.

Raw agreement flatters any label that dominates. Most pooled documents get a 0, so
two people who never read a word could still agree most of the time by answering 0.
Cohen's kappa takes out the agreement that chance alone would give.

Two numbers are reported. ``kappa`` compares all three grades. ``helps_kappa`` asks
only whether a document helps at all, because that is the line MRR and R@1 use: the
border between 1 and 2 moves nDCG, and a borderline grade should not hide agreement
on what the headline metrics actually read.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from hinglish_search.annotate.store import Store
from hinglish_search.schema import Qrel

GRADES = (0, 1, 2)


def cohens_kappa(first: Sequence[int], second: Sequence[int]) -> float:
    """Agreement beyond chance: 1 is perfect, 0 is what chance gives.

    It is undefined, and returned as NaN, when both people gave one same label to
    everything. Chance explains all of that agreement, so it proves nothing.
    """
    if len(first) != len(second):
        raise ValueError("both judges need a label for every item")
    size = len(first)
    if size == 0:
        return float("nan")
    observed = sum(left == right for left, right in zip(first, second)) / size
    counts_first, counts_second = Counter(first), Counter(second)
    expected = sum(counts_first[label] * counts_second[label] for label in counts_first) / size**2
    if expected == 1.0:
        return float("nan")
    return (observed - expected) / (1.0 - expected)


@dataclass(frozen=True)
class Disagreement:
    query_id: str
    doc_id: str
    first: int
    second: int


@dataclass(frozen=True)
class Agreement:
    pairs: int
    queries: int
    observed: float
    kappa: float
    helps_kappa: float
    confusion: list[list[int]]  # row: first judge's grade, column: second judge's
    disagreements: list[Disagreement]


def compare(first: Sequence[Qrel], second: Sequence[Qrel]) -> Agreement:
    """Compare two sets of judgments on the documents both people judged."""
    first_rows = {(row.query_id, row.doc_id): row for row in first}
    shared = [
        (first_rows[(row.query_id, row.doc_id)], row)
        for row in second
        if (row.query_id, row.doc_id) in first_rows
    ]

    own_work = sorted({one.query_id for one, other in shared if one.judge == other.judge})
    if own_work:
        raise ValueError(f"one person judged both sides of: {own_work[:5]}")

    left = [one.relevance for one, _ in shared]
    right = [other.relevance for _, other in shared]
    agreed = sum(one == other for one, other in zip(left, right))
    confusion = [[0 for _ in GRADES] for _ in GRADES]
    for one, other in zip(left, right):
        confusion[one][other] += 1

    return Agreement(
        pairs=len(shared),
        queries=len({one.query_id for one, _ in shared}),
        observed=agreed / len(shared) if shared else float("nan"),
        kappa=cohens_kappa(left, right),
        helps_kappa=cohens_kappa([grade > 0 for grade in left], [grade > 0 for grade in right]),
        confusion=confusion,
        disagreements=[
            Disagreement(one.query_id, one.doc_id, one.relevance, other.relevance)
            for one, other in shared
            if one.relevance != other.relevance
        ],
    )


def agreement_report(store: Store) -> Agreement:
    """Compare both passes, including queries later found to have no answer."""
    return compare(store.qrels() + store.no_answer_qrels(), store.second_qrels())


def format_agreement(report: Agreement) -> str:
    lines = [
        f"Second judge: {report.pairs} shared judgments on {report.queries} queries",
        f"Raw agreement {report.observed:.3f}",
        f"Cohen's kappa, all three grades {report.kappa:.3f}",
        f"Cohen's kappa, helps or not {report.helps_kappa:.3f}",
        "",
        "First judge in rows, second judge in columns",
        "      " + "".join(f"{grade:>6}" for grade in GRADES),
    ]
    for grade, row in zip(GRADES, report.confusion):
        lines.append(f"{grade:>6}" + "".join(f"{count:>6}" for count in row))
    if report.disagreements:
        lines += ["", "Talk these through:"]
        lines += [
            f"  {item.query_id} {item.doc_id}: {item.first} vs {item.second}"
            for item in report.disagreements
        ]
    return "\n".join(lines)
