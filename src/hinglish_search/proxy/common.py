"""Steps every proxy builder shares: fetch a pinned file, then write a checked set.

Third-party repositories change without warning. A silent change would move every
score, so each file is pinned by checksum and any surprise stops the build.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path

from hinglish_search.corpus.fetch import Page, PoliteClient
from hinglish_search.paths import EXTERNAL_DIR
from hinglish_search.schema import Doc, Qrel, Query, write_jsonl
from hinglish_search.testset import QRELS_NAME, QUERIES_NAME, validate_testset

DOCS_NAME = "docs.jsonl"
HTTP_CACHE_DIR = EXTERNAL_DIR / "http"  # raw downloads stay with the third-party data

# ``Doc`` requires a title, but a one-sentence document has none. Repeating the
# sentence would double it in ``doc_to_text``, unlike the Patle scores and TF-IDF
# floors these sets are compared with. A lone full stop adds no word.
NO_TITLE = "."


def fetch_verified(client: PoliteClient, url: str, sha256: str) -> Page:
    """Fetch a pinned file. Anything but the exact expected bytes stops the build."""
    if not client.robots_allows(url):
        raise PermissionError(f"robots.txt forbids {url}")
    page = client.get(url)
    if page.status != 200:
        raise ValueError(f"{url}: HTTP {page.status}")
    digest = hashlib.sha256(page.content).hexdigest()
    if digest != sha256:
        raise ValueError(f"{url}: expected sha256 {sha256}, got {digest}")
    return page


def require_counts(actual: Mapping[str, int], expected: Mapping[str, int]) -> None:
    """Stop if a count differs from the one checked by hand against the source."""
    wrong = {
        name: {"expected": count, "actual": actual.get(name)}
        for name, count in expected.items()
        if actual.get(name) != count
    }
    if wrong:
        raise ValueError(f"counts moved: {wrong}")


def write_query_set(
    directory: Path,
    docs: Sequence[Doc],
    queries: Sequence[Query],
    qrels: Sequence[Qrel],
    expected: Mapping[str, int],
) -> dict[str, int]:
    """Check a query set, then write it. A set that fails is never written."""
    counts = {"documents": len(docs), "queries": len(queries), "judgments": len(qrels)}
    require_counts(counts, expected)
    problems = validate_testset(queries, qrels, docs)
    if problems:
        raise ValueError(f"{len(problems)} problems, first few: {problems[:5]}")
    directory = Path(directory)
    write_jsonl(directory / DOCS_NAME, docs)
    write_jsonl(directory / QUERIES_NAME, queries)
    write_jsonl(directory / QRELS_NAME, qrels)
    return counts
