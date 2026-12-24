"""Import voluntary offline submissions into a separate, unjudged human collection."""

import argparse
import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from hinglish_search.annotate.store import Refused, Store
from hinglish_search.annotate.writing import check_text, clean_pseudonym, new_query
from hinglish_search.paths import TESTSET_DIR
from hinglish_search.testset import QUERIES_NAME, validate_queries
from hinglish_search.text import normalize

DOMAINS = (
    "finance",
    "healthcare",
    "education",
    "travel",
    "shopping",
    "entertainment",
    "technology",
    "government",
    "support",
    "everyday",
)
GOAL = 50


class Entry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    domain: str
    text: str
    tags: list[str] = Field(default_factory=list)


class Submission(BaseModel):
    model_config = ConfigDict(extra="forbid")
    writer: str
    consent: StrictBool
    independent: StrictBool
    entries: list[Entry] = Field(min_length=1, max_length=500)


def receive(store, submission):
    if not (submission.consent and submission.independent):
        raise Refused("Consent and independent authorship are required")
    writer = clean_pseudonym(submission.writer)
    check_text(writer)
    with store.locked():
        store.require_writing()
        rows = store.queries()
        before = len(rows)
        seen = {normalize(q.text) for q in store.written()}
        for entry in submission.entries:
            if entry.domain not in DOMAINS:
                raise Refused("Unknown domain")
            text = check_text(entry.text)
            key = normalize(text)
            if key in seen:
                continue
            rows.append(new_query(rows, writer, text, entry.tags, domain=entry.domain))
            seen.add(key)
        if validate_queries(rows):
            raise Refused("Resolve existing query issues first")
        if len(rows) > before:
            store.record_grant(writer, via="form")
            store.replace(QUERIES_NAME, rows)
        return len(rows) - before


def progress(store):
    rows = store.written()
    writers = Counter(q.author for q in rows)
    domains = Counter(q.domain for q in rows)
    return {
        "stage": store.stage(),
        "queries": len(rows),
        "writers": len(writers),
        "largest_writer_share": max(writers.values(), default=0) / max(1, len(rows)),
        "writers_missing_grants": len(set(writers) - store.granted()),
        "by_domain": {
            d: {
                "count": domains[d],
                "remaining": max(0, GOAL - domains[d]),
                "writers": len({q.author for q in rows if q.domain == d}),
            }
            for d in DOMAINS
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path, nargs="?")
    args = parser.parse_args()
    store = Store(TESTSET_DIR / "multidomain")
    if args.submission:
        submission = Submission.model_validate_json(args.submission.read_bytes())
        added = receive(store, submission)
        print("Added", added, "duplicates", len(submission.entries) - added)
    print(json.dumps(progress(store), indent=2))


if __name__ == "__main__":
    main()
