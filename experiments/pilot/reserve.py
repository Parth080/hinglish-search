"""Verify held-out public tasks without running models or exposing individual examples."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from hinglish_search.paths import PROXY_DIR
from hinglish_search.schema import Doc, Qrel, Query, read_jsonl
from hinglish_search.text import normalize

SIZES = {"hinglish_top": (2005, 7713), "patle": (104, 560)}


def verify(queries, docs, qrels):
    by_id = {q.query_id: q for q in queries}
    groups = {d.doc_id: d.group_id or d.doc_id for d in docs}
    if len(by_id) != len(queries) or len(groups) != len(docs):
        raise ValueError("Duplicate identifiers")
    sides = {"dev": set(), "test": set()}
    texts = {"dev": set(), "test": set()}
    answered = set()
    for q in queries:
        if q.split not in sides:
            raise ValueError("Missing split")
        texts[q.split].add(normalize(q.text))
    for r in qrels:
        if r.query_id not in by_id or r.doc_id not in groups:
            raise ValueError("Dangling judgment")
        if r.relevance > 0:
            sides[by_id[r.query_id].split].add(groups[r.doc_id])
            answered.add(r.query_id)
    if answered != set(by_id) or not all(sides.values()):
        raise ValueError("Missing answers or split")
    if sides["dev"] & sides["test"]:
        raise ValueError("Shared answer groups")
    if texts["dev"] & texts["test"]:
        raise ValueError("Shared normalized questions")
    return {
        "dev": sum(q.split == "dev" for q in queries),
        "test": sum(q.split == "test" for q in queries),
        "shared_normalized_questions": len(texts["dev"] & texts["test"]),
        "test_groups": len(sides["test"]),
        "test_domains": dict(Counter(q.domain for q in queries if q.split == "test")),
    }


def fingerprint(rows):
    """Ignore download dates, which change on every fresh install."""
    digest = hashlib.sha256()
    for row in rows:
        data = row.model_dump(exclude={"retrieved_on"})
        digest.update((json.dumps(data, sort_keys=True) + "\n").encode())
    return digest.hexdigest()


def snapshot(root):
    report = {}
    for name, size in SIZES.items():
        path = root / name
        queries = read_jsonl(path / "queries.jsonl", Query)
        docs = read_jsonl(path / "docs.jsonl", Doc)
        qrels = read_jsonl(path / "qrels.jsonl", Qrel)
        files = {
            "queries": fingerprint(queries),
            "docs": fingerprint(docs),
            "qrels": fingerprint(qrels),
        }
        result = verify(queries, docs, qrels)
        if (result["dev"], result["test"]) != size:
            raise ValueError(f"Unexpected split sizes for {name}")
        report[name] = {**result, "files": files}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proxy", type=Path, default=PROXY_DIR)
    parser.add_argument("--lock", type=Path, default=Path(__file__).with_name("holdout.json"))
    args = parser.parse_args()
    report = snapshot(args.proxy)
    if args.lock.exists():
        if json.loads(args.lock.read_text()) != report:
            raise ValueError("Public task changed since reservation")
    else:
        with args.lock.open("x") as f:
            json.dump(report, f, sort_keys=True, indent=2)
            f.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
