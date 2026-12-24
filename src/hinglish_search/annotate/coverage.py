"""Progress against the targets, for the person running the test set.

This report is for the owner, and must not be shown to writers. A writer who sees
that ``nhi`` is under target starts typing ``nhi`` on purpose, and the token table
then measures the report instead of how people type. Ask for top-ups by need.

The held-out count needs care. ``heldout_test_query_ids`` counts test queries, and
queries only get a split at the final freeze. Until then this report runs the same
deterministic split on the judgments so far and labels the result as projected.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from hinglish_search.annotate.judging import judging_progress
from hinglish_search.annotate.store import Store
from hinglish_search.annotate.topics import topic_echoes
from hinglish_search.annotate.writing import TARGET_QUERIES, writers_without_grant
from hinglish_search.paths import DOCS_PATH, EXTERNAL_DIR
from hinglish_search.schema import QUERY_TAGS, Doc, Qrel, Query, read_jsonl
from hinglish_search.testset import (
    MAX_WRITER_SHARE,
    MIN_HELDOUT_TEST_QUERIES,
    MIN_PUBLISHABLE_TEST_QUERIES,
    MIN_WRITERS,
    assign_query_splits,
    check_gate,
    heldout_test_query_ids,
)
from hinglish_search.text import is_mixed_script, tokenize

MIXED_SCRIPT_TARGET = 0.05
MIXED_SCRIPT_TOLERANCE = 0.02
NO_ANSWER_TARGET = 50  # about this many, scored apart by false-answer rate

MEDIQ_TOKENS_PATH = EXTERNAL_DIR / "mediq_tokens.json"
# Each pair is a chat form and its full form. Real typing uses the chat forms often
# and LLM-written queries almost never do, so this is the style check that matters.
TOKEN_PAIRS = (
    ("nhi", "nahi"),
    ("h", "hai"),
    ("kb", "kab"),
    ("kre", "kare"),
    ("krna", "karna"),
    ("kese", "kaise"),
    ("kr", "kar"),
    ("krne", "karne"),
    ("rha", "raha"),
    ("tk", "tak"),
    ("pr", "par"),
    ("skta", "sakta"),
    ("skte", "sakte"),
    ("mjhe", "mujhe"),
    ("muje", "mujhe"),
)


def _writers(queries: Sequence[Query]) -> dict:
    """Writer shares over ``queries.jsonl`` alone, the same way the gate counts them."""
    counts = Counter(query.author or "?" for query in queries)
    total = len(queries)
    table = {writer: count / total for writer, count in counts.most_common()}
    return {
        "shares": table,
        "counts": dict(counts.most_common()),
        "min_writers": MIN_WRITERS,
        "max_share": MAX_WRITER_SHARE,
        "met": len(counts) >= MIN_WRITERS and max(table.values(), default=0) <= MAX_WRITER_SHARE,
    }


def _mixed_script(queries: Sequence[Query]) -> dict:
    mixed = sum(is_mixed_script(query.text) for query in queries)
    share = mixed / len(queries) if queries else 0.0
    return {
        "count": mixed,
        "share": share,
        "target": MIXED_SCRIPT_TARGET,
        "met": abs(share - MIXED_SCRIPT_TARGET) <= MIXED_SCRIPT_TOLERANCE,
    }


def _domains(queries: Sequence[Query], qrels: Sequence[Qrel], docs: Sequence[Doc]) -> dict:
    """Two views: the area a prompt leaned toward, and where answers really landed."""
    leaning = Counter(query.domain or "no area" for query in queries)
    domain_of = {doc.doc_id: doc.domain for doc in docs}
    answered: dict[str, set[str]] = {}
    for qrel in qrels:
        if qrel.relevance > 0 and qrel.doc_id in domain_of:
            answered.setdefault(domain_of[qrel.doc_id], set()).add(qrel.query_id)
    return {
        "by_prompt": dict(leaning.most_common()),
        "by_answer": dict(
            sorted(
                ((domain, len(ids)) for domain, ids in answered.items()),
                key=lambda item: (-item[1], item[0]),
            )
        ),
    }


def _heldout(queries: Sequence[Query], qrels: Sequence[Qrel], docs: Sequence[Doc]) -> dict:
    projected = any(query.split is None for query in queries)
    if projected:
        doc_groups = {doc.doc_id: doc.group_id or doc.doc_id for doc in docs}
        queries = assign_query_splits(queries, qrels, doc_groups)
    reaching = len(heldout_test_query_ids(queries, qrels, docs))
    test_queries = sum(query.split == "test" for query in queries)
    return {
        "projected": projected,
        "reaching": reaching,
        "target": MIN_HELDOUT_TEST_QUERIES,
        "test_queries": test_queries,
        "min_test_queries": MIN_PUBLISHABLE_TEST_QUERIES,
        "met": reaching >= MIN_HELDOUT_TEST_QUERIES,
    }


def _short_share(short: int, full: int) -> float | None:
    return short / (short + full) if short + full else None


def _read_reference(path: Path) -> dict | None:
    """The reference table: ``forms`` maps a token to its count, ``source`` names it."""
    if not Path(path).exists():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def token_table(queries: Sequence[Query], forms: dict[str, int] | None) -> list[dict]:
    """Chat-form counts, here and in the reference, as a share of each pair."""
    counts = Counter(token for query in queries for token in tokenize(query.text))
    rows = []
    for short, full in TOKEN_PAIRS:
        row = {
            "short": short,
            "full": full,
            "short_count": counts[short],
            "full_count": counts[full],
            "short_share": _short_share(counts[short], counts[full]),
            "reference_short_share": None,
        }
        if forms is not None:
            row["reference_short_share"] = _short_share(forms.get(short, 0), forms.get(full, 0))
        rows.append(row)
    return rows


def build_report(
    store: Store, docs_path: Path = DOCS_PATH, reference_path: Path = MEDIQ_TOKENS_PATH
) -> dict:
    """Everything the owner needs to decide what to ask for next."""
    queries = store.queries()
    written = store.written()
    qrels = store.qrels()
    corpus_exists = Path(docs_path).exists()
    docs = read_jsonl(docs_path, Doc) if corpus_exists else []
    by_tag = Counter(tag for query in written for tag in query.tags)
    reference = _read_reference(reference_path)
    gate = check_gate(store.directory, docs_path)
    return {
        "stage": store.stage(),
        "written": len(written),
        "target": TARGET_QUERIES,
        "no_answer": {"count": len(store.no_answer()), "target": NO_ANSWER_TARGET},
        "writers": _writers(queries),
        "writers_without_grant": writers_without_grant(store),
        "tags": {tag: by_tag.get(tag, 0) for tag in QUERY_TAGS},
        "domains": _domains(queries, qrels, docs),
        "heldout": _heldout(queries, qrels, docs) if corpus_exists else None,
        "mixed_script": _mixed_script(written),
        "judging": judging_progress(store),
        "tokens": token_table(written, reference["forms"] if reference else None),
        "reference": reference["source"]["name"] if reference else None,
        "prompt_echoes": topic_echoes(docs),
        "gate": {"publishable": gate.publishable, "reasons": gate.reasons},
    }


def _mark(met: bool) -> str:
    return "[ok]" if met else "[  ]"


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def _spread(counts: dict[str, int]) -> str:
    return ", ".join(f"{name} {count}" for name, count in counts.items()) or "none yet"


def _writer_lines(report: dict) -> list[str]:
    writers = report["writers"]
    rule = f"need {writers['min_writers']}, nobody above {writers['max_share']:.0%}"
    lines = [f"{_mark(writers['met'])} Writers: {len(writers['counts'])}, {rule}"]
    lines += [
        f"     {writer}: {count} ({writers['shares'][writer]:.0%})"
        for writer, count in writers["counts"].items()
    ]
    if report["writers_without_grant"]:
        lines.append(f"[  ] No CC BY 4.0 grant from: {', '.join(report['writers_without_grant'])}")
    return lines


def _heldout_lines(report: dict) -> list[str]:
    heldout = report["heldout"]
    if heldout is None:
        return ["[  ] Held-out reach: no corpus built yet"]
    label = "projected " if heldout["projected"] else ""
    reach = f"{heldout['reaching']} {label}test queries reach held-out documents"
    total = f"{heldout['test_queries']} {label}test queries in all"
    return [
        f"{_mark(heldout['met'])} Held-out reach: {reach}, need {heldout['target']}",
        f"     {total}, need {heldout['min_test_queries']}",
    ]


def _token_lines(report: dict) -> list[str]:
    source = report["reference"] or "no reference table found"
    lines = [f"Chat forms, as a share of each pair, against {source}"]
    for row in report["tokens"]:
        counts = f"{row['short_count']} vs {row['full_count']}"
        share = _percent(row["short_share"])
        reference = _percent(row["reference_short_share"])
        lines.append(
            f"     {row['short']} vs {row['full']}: {counts}, {share}, reference {reference}"
        )
    return lines


def _judging_lines(report: dict) -> list[str]:
    judging = report["judging"]
    no_answer = report["no_answer"]
    states = (
        f"{judging['queries_done']} done, {judging['queries_open']} open, "
        f"{judging['queries_need_answer']} need an answer or a no-answer mark"
    )
    return [
        f"No answer in the corpus: {no_answer['count']}, target about {no_answer['target']}",
        f"Judged: {judging['judged_pairs']} of {judging['pooled_pairs']} pooled pairs, "
        + f"plus {judging['found_by_search']} found by search",
        f"Queries: {states}",
        f"Second judge: {judging['second_done']} of {judging['second_sample']} sampled queries",
    ]


def format_report(report: dict) -> str:
    """The report as plain text for a terminal."""
    mixed = report["mixed_script"]
    mixed_counts = f"{mixed['count']} queries, {mixed['share']:.1%}"
    domains = report["domains"]
    gate = report["gate"]
    lines = [
        f"Stage: {report['stage']}",
        f"{_mark(report['written'] >= report['target'])} Queries: {report['written']} written, "
        + f"target {report['target']}",
        *_writer_lines(report),
        "Tags: " + ", ".join(f"{tag} {count}" for tag, count in report["tags"].items()),
        f"Area of the prompt: {_spread(domains['by_prompt'])}",
        f"Domain of the answers: {_spread(domains['by_answer'])}",
        *_heldout_lines(report),
        f"{_mark(mixed['met'])} Mixed script: {mixed_counts}, target near {mixed['target']:.0%}",
        *_judging_lines(report),
        *_token_lines(report),
        *[
            f"[  ] Prompt {topic_id} repeats corpus wording: {words}"
            for topic_id, words in report["prompt_echoes"]
        ],
        "Gate: publishable" if gate["publishable"] else "Gate: not publishable yet",
        *[f"     {reason}" for reason in gate["reasons"]],
    ]
    return "\n".join(lines)
