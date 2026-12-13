"""The official benchmark: validation, staged freezing, the dev/test split and the gate.

The order of work is what makes the benchmark trustworthy, so it is enforced:

1. People write queries from their own needs, without seeing documents.
2. ``freeze_queries`` fingerprints the query text.
3. Candidate documents are pooled from several models and judged by people.
4. ``freeze_judgments`` checks the text did not change, splits the set and
   fingerprints everything.

The gate exists because the most tempting mistake here is publishing a number
that was not earned. ``check_gate`` answers one question: may a score measured on
this query set be presented as a benchmark result? It says yes only if the set
was written by several people, covers held-out documents, is large enough, and is
byte-for-byte what was frozen, against the same corpus.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from hinglish_search.paths import DOCS_PATH, TESTSET_DIR
from hinglish_search.schema import Doc, Qrel, Query, read_jsonl, write_jsonl
from hinglish_search.text import normalize

MANIFEST_NAME = "MANIFEST.json"
QUERIES_NAME = "queries.jsonl"
QRELS_NAME = "qrels.jsonl"
NO_ANSWER_NAME = "no_answer.jsonl"  # queries the corpus cannot answer, scored separately

MIN_PUBLISHABLE_TEST_QUERIES = 300
MIN_HELDOUT_TEST_QUERIES = 150  # the pre-registered headline needs this many
MIN_WRITERS = 3
MAX_WRITER_SHARE = 0.6  # one person's habits must not define "how Indians type"
DEV_FRACTION = 0.2
SPLIT_SALT = "hinglish-search-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def query_text_fingerprint(queries: Sequence[Query]) -> str:
    """Fingerprint of who wrote what, unaffected by later split assignment."""
    rows = sorted((query.query_id, query.text, query.author or "") for query in queries)
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


def validate_queries(queries: Sequence[Query]) -> list[str]:
    """Problems that can be found before any document is judged."""
    problems: list[str] = []
    seen_ids: set[str] = set()
    seen_text: dict[str, str] = {}
    for query in queries:
        if query.query_id in seen_ids:
            problems.append(f"duplicate query id: {query.query_id}")
        seen_ids.add(query.query_id)
        key = normalize(query.text)
        if key in seen_text:
            problems.append(f"duplicate query text: {query.query_id} repeats {seen_text[key]}")
        seen_text.setdefault(key, query.query_id)
        if query.provenance == "human" and not query.author:
            problems.append(f"human query has no writer pseudonym: {query.query_id}")
    return problems


def validate_testset(
    queries: Sequence[Query], qrels: Sequence[Qrel], docs: Sequence[Doc]
) -> list[str]:
    """Return every problem found. An empty list means the set is usable."""
    problems = validate_queries(queries)
    query_ids = {query.query_id for query in queries}
    doc_ids = {doc.doc_id for doc in docs}

    answered: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    for qrel in qrels:
        if qrel.query_id not in query_ids:
            problems.append(f"judgment for unknown query: {qrel.query_id}")
        if qrel.doc_id not in doc_ids:
            problems.append(f"judgment for unknown document: {qrel.doc_id}")
        pair = (qrel.query_id, qrel.doc_id)
        if pair in seen_pairs:
            problems.append(f"duplicate judgment: {pair}")
        seen_pairs.add(pair)
        if qrel.relevance > 0:
            answered.add(qrel.query_id)

    for missing in sorted(query_ids - answered):
        problems.append(f"query has no answering document: {missing}")
    return problems


def assign_query_splits(
    queries: Sequence[Query],
    qrels: Sequence[Qrel],
    doc_groups: Mapping[str, str],
    dev_fraction: float = DEV_FRACTION,
    salt: str = SPLIT_SALT,
) -> list[Query]:
    """Split queries into dev and test, deterministically, by answer.

    Every training decision, including the choice of base model, is made on dev.
    The test split stays untouched until the final score, because evaluating on
    it after each run would tune the model to it.

    Queries sharing an answer always land on the same side. Otherwise a dev
    query could give away a test query's answer.
    """
    parent: dict[str, str] = {}

    def find(item: str) -> str:
        parent.setdefault(item, item)
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    answers: dict[str, list[str]] = {}
    for qrel in qrels:
        if qrel.relevance > 0:
            answers.setdefault(qrel.query_id, []).append(doc_groups.get(qrel.doc_id, qrel.doc_id))

    for groups in answers.values():
        first = f"group:{groups[0]}"
        for other in groups[1:]:
            parent[find(f"group:{other}")] = find(first)

    def side(query: Query) -> str:
        groups = answers.get(query.query_id)
        anchor = find(f"group:{groups[0]}") if groups else f"query:{query.query_id}"
        digest = hashlib.sha256(f"{salt}:{anchor}".encode()).digest()
        return "dev" if int.from_bytes(digest[:8], "big") / 2**64 < dev_fraction else "test"

    return [query.model_copy(update={"split": side(query)}) for query in queries]


def _all_written_queries(testset_dir: Path) -> list[Query]:
    """Everything people wrote, including queries later found to have no answer.

    Judging moves a query with no answer into its own file. That is a finding,
    not an edit, so the fingerprint has to cover both files together.
    """
    queries = read_jsonl(testset_dir / QUERIES_NAME, Query)
    no_answer_path = testset_dir / NO_ANSWER_NAME
    if no_answer_path.exists():
        queries.extend(read_jsonl(no_answer_path, Query))
    return queries


def freeze_queries(version: str, testset_dir: Path = TESTSET_DIR, overwrite: bool = False) -> dict:
    """Stage one: fingerprint the query text before any document is judged."""
    testset_dir = Path(testset_dir)
    manifest_path = testset_dir / MANIFEST_NAME
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(
            f"{manifest_path} already exists. A frozen set must not change quietly; "
            "bump the version and pass overwrite=True if that is really what you want."
        )

    queries = _all_written_queries(testset_dir)
    problems = validate_queries(queries)
    if problems:
        raise ValueError(f"{len(problems)} problems, first few: {problems[:5]}")

    manifest = {
        "version": version,
        "stage": "queries_frozen",
        "queries_frozen_on": date.today().isoformat(),
        "query_text_fingerprint": query_text_fingerprint(queries),
        "n_queries": len(queries),
        "writers": dict(sorted(Counter(query.author or "?" for query in queries).items())),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def freeze_judgments(testset_dir: Path = TESTSET_DIR, docs_path: Path = DOCS_PATH) -> dict:
    """Stage two: check nothing moved, split the set and fingerprint everything."""
    testset_dir = Path(testset_dir)
    manifest_path = testset_dir / MANIFEST_NAME
    if not manifest_path.exists():
        raise FileNotFoundError("run freeze_queries first, before anyone judges documents")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("stage") != "queries_frozen":
        raise ValueError(f"expected stage queries_frozen, found {manifest.get('stage')}")

    queries_path = testset_dir / QUERIES_NAME
    qrels_path = testset_dir / QRELS_NAME
    queries = read_jsonl(queries_path, Query)
    qrels = read_jsonl(qrels_path, Qrel)
    docs = read_jsonl(docs_path, Doc)

    written = _all_written_queries(testset_dir)
    if query_text_fingerprint(written) != manifest["query_text_fingerprint"]:
        raise ValueError("queries changed after they were frozen; judgments cannot be trusted")
    problems = validate_testset(queries, qrels, docs)
    if problems:
        raise ValueError(f"{len(problems)} problems, first few: {problems[:5]}")

    doc_groups = {doc.doc_id: doc.group_id or doc.doc_id for doc in docs}
    write_jsonl(queries_path, assign_query_splits(queries, qrels, doc_groups))
    frozen = read_jsonl(queries_path, Query)

    manifest.update(
        {
            "stage": "judgments_frozen",
            "judgments_frozen_on": date.today().isoformat(),
            "queries_sha256": _sha256(queries_path),
            "qrels_sha256": _sha256(qrels_path),
            "corpus_sha256": _sha256(Path(docs_path)),
            "n_dev": sum(query.split == "dev" for query in frozen),
            "n_test": sum(query.split == "test" for query in frozen),
            "n_no_answer": len(written) - len(queries),
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def heldout_test_query_ids(
    queries: Sequence[Query], qrels: Sequence[Qrel], docs: Sequence[Doc]
) -> set[str]:
    """Test queries with a right answer on a document training never saw.

    This set is the pre-registered headline: it is the only place a score proves
    the model generalizes instead of remembering.
    """
    unseen = {doc.doc_id for doc in docs if doc.split in ("heldout", "heldout_source")}
    test_ids = {query.query_id for query in queries if query.split == "test"}
    return {
        qrel.query_id
        for qrel in qrels
        if qrel.relevance > 0 and qrel.query_id in test_ids and qrel.doc_id in unseen
    }


@dataclass
class Gate:
    publishable: bool
    reasons: list[str] = field(default_factory=list)

    @property
    def stamp(self) -> str:
        if self.publishable:
            return "Frozen human-written benchmark."
        return "NOT A BENCHMARK RESULT: " + "; ".join(self.reasons)


def check_gate(set_dir: Path = TESTSET_DIR, docs_path: Path = DOCS_PATH) -> Gate:
    """Decide whether scores on this query set may be published."""
    set_dir = Path(set_dir)
    reasons: list[str] = []
    queries_path = set_dir / QUERIES_NAME
    qrels_path = set_dir / QRELS_NAME
    manifest_path = set_dir / MANIFEST_NAME

    if not queries_path.exists() or not qrels_path.exists():
        return Gate(False, [f"no query set in {set_dir}"])

    queries = read_jsonl(queries_path, Query)
    qrels = read_jsonl(qrels_path, Qrel)

    not_human = sorted({query.provenance for query in queries} - {"human"})
    if not_human:
        reasons.append(f"not written by people ({', '.join(not_human)})")

    test_queries = [query for query in queries if query.split == "test"]
    if len(test_queries) < MIN_PUBLISHABLE_TEST_QUERIES:
        reasons.append(
            f"only {len(test_queries)} test queries, need {MIN_PUBLISHABLE_TEST_QUERIES}"
        )

    writers = Counter(query.author or "?" for query in queries)
    if len(writers) < MIN_WRITERS:
        reasons.append(f"only {len(writers)} writers, need {MIN_WRITERS}")
    if queries and max(writers.values()) / len(queries) > MAX_WRITER_SHARE:
        reasons.append(f"one writer wrote more than {MAX_WRITER_SHARE:.0%} of the queries")

    if Path(docs_path).exists():
        docs = read_jsonl(docs_path, Doc)
        unseen = len(heldout_test_query_ids(queries, qrels, docs))
        if unseen < MIN_HELDOUT_TEST_QUERIES:
            reasons.append(
                f"only {unseen} test queries reach held-out documents, "
                f"need {MIN_HELDOUT_TEST_QUERIES}"
            )

    if not manifest_path.exists():
        reasons.append("not frozen")
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("stage") != "judgments_frozen":
            reasons.append("judgments not frozen")
        else:
            if _sha256(queries_path) != manifest["queries_sha256"]:
                reasons.append("queries changed after freezing")
            if _sha256(qrels_path) != manifest["qrels_sha256"]:
                reasons.append("judgments changed after freezing")
            if (
                not Path(docs_path).exists()
                or _sha256(Path(docs_path)) != manifest["corpus_sha256"]
            ):
                reasons.append("corpus changed after freezing")

    return Gate(not reasons, reasons)
