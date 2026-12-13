"""Patle et al. support queries: a cross-check closer to this project's task.

Task: a Roman Hinglish paraphrase retrieves the English cached entry for its intent.

Only paraphrases are used. The repo's own note says 277 of the 332 Romanized hard
negatives duplicate cached queries, so they do not test near-misses.

The data is CC BY 4.0: Arti Patle, Prasad Dhend, Tulsi Choudhari,
hinglish-semantic-cache-eval (2026). An LLM drafted it and people reviewed it, so
its provenance is ``llm-pilot`` and a score here is never a benchmark result.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from hinglish_search.corpus.build import assign_groups
from hinglish_search.corpus.fetch import PoliteClient
from hinglish_search.paths import PROXY_DIR
from hinglish_search.proxy.common import (
    NO_TITLE,
    fetch_verified,
    require_counts,
    write_query_set,
)
from hinglish_search.schema import Doc, Qrel, Query
from hinglish_search.testset import assign_query_splits

SOURCE_ID = "patle"
REPO_URL = "https://github.com/PrasadDhend/hinglish-semantic-cache-eval"
COMMIT = "364ee982cb5be7d03035bafddb52b0a39811c739"  # a corrected negative set is planned
BASE_URL = (
    "https://raw.githubusercontent.com/PrasadDhend/hinglish-semantic-cache-eval/"
    f"{COMMIT}/data/annotated"
)
ENGLISH_SHA256 = "2ee24156d77334ed8fea99d14c859025253cf51138cda63c4996338fe7a325c7"
ROMANIZED_SHA256 = "67a5386ad74ac6e105d317c33380db6fc85888c9d83c3b26bb27fc91df9f9846"
REQUIRED_FIELDS = {"record_id", "equivalence_class_id", "condition", "role", "text"}
EXPECTED_ROLES = {"canonical": 166, "paraphrase": 664, "hard_negative": 332}
EXPECTED_COUNTS = {"documents": 166, "queries": 664, "judgments": 664}


def parse_records(text: str, condition: str) -> list[dict]:
    """Read one JSONL file, checking each record's shape and its condition."""
    records = [json.loads(line) for line in text.splitlines() if line.strip()]
    for number, record in enumerate(records, start=1):
        if not REQUIRED_FIELDS <= record.keys() or record["condition"] != condition:
            raise ValueError(f"line {number}: not a {condition} record: {record}")
    return records


def build_query_set(
    english: Sequence[dict], romanized: Sequence[dict], retrieved_on: str
) -> tuple[list[Doc], list[Query], list[Qrel]]:
    """One document per English canonical, one query per Roman paraphrase."""
    docs = [
        Doc(
            doc_id=f"patle-{record['equivalence_class_id']}",
            source_id=SOURCE_ID,
            domain=record["equivalence_class_id"].split(".")[0],
            lang="en",
            title=NO_TITLE,
            text=record["text"],
            url=f"{REPO_URL}#{record['equivalence_class_id']}",
            retrieved_on=retrieved_on,
            split="heldout",
        )
        for record in english
        if record["role"] == "canonical"
    ]
    grouped = assign_groups(docs)
    doc_ids = {doc.doc_id for doc in grouped}

    queries: list[Query] = []
    qrels: list[Qrel] = []
    for record in romanized:
        if record["role"] != "paraphrase":
            continue
        doc_id = f"patle-{record['equivalence_class_id']}"
        if doc_id not in doc_ids:
            raise ValueError(f"{record['record_id']} has no canonical entry")
        queries.append(
            Query(
                query_id=record["record_id"],
                text=record["text"],
                tags=["code_mixed"],
                domain=record["equivalence_class_id"].split(".")[0],
                provenance="llm-pilot",
            )
        )
        qrels.append(Qrel(query_id=record["record_id"], doc_id=doc_id))

    doc_groups = {doc.doc_id: str(doc.group_id) for doc in grouped}
    return grouped, assign_query_splits(queries, qrels, doc_groups), qrels


def build(client: PoliteClient, out_dir: Path = PROXY_DIR) -> dict[str, int]:
    """Fetch, check and write the Patle query set."""
    english_page = fetch_verified(client, f"{BASE_URL}/en.jsonl", ENGLISH_SHA256)
    romanized_page = fetch_verified(client, f"{BASE_URL}/hi_rom.jsonl", ROMANIZED_SHA256)
    english = parse_records(english_page.content.decode("utf-8"), "en")
    romanized = parse_records(romanized_page.content.decode("utf-8"), "hi_rom")
    for records in (english, romanized):
        require_counts(Counter(record["role"] for record in records), EXPECTED_ROLES)

    docs, queries, qrels = build_query_set(english, romanized, english_page.fetched_at[:10])
    written = write_query_set(out_dir / SOURCE_ID, docs, queries, qrels, EXPECTED_COUNTS)
    return {
        **written,
        "answer_groups": len({doc.group_id for doc in docs}),
        "dev_queries": sum(query.split == "dev" for query in queries),
        "test_queries": sum(query.split == "test" for query in queries),
    }
