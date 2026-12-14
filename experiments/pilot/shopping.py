"""Protect upstream shopping queries and English glosses before building training data."""

import argparse
import json
from collections import Counter
from pathlib import Path

from hinglish_search.paths import PROXY_DIR
from hinglish_search.schema import Query, write_jsonl
from hinglish_search.serve.encoder import sha256_of


def register(path, proxy=PROXY_DIR):
    records = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if len(records) != 348 or len({str(row["query_id"]) for row in records}) != 348:
        raise ValueError("Expected the 348 distinct shopping query IDs")
    queries = []
    for row in records:
        for field in ("text", "gloss"):
            queries.append(
                Query(
                    query_id=f"{row['query_id']}-{field}",
                    text=row[field],
                    domain=row["domain"],
                    provenance="external",
                    split="test",
                )
            )
    version = sha256_of(path)
    write_jsonl(proxy / "external" / "shopping" / version / "queries.jsonl", queries)
    return {
        "sha256": version,
        "protected_rows": len(queries),
        "languages": dict(Counter(r["lang"] for r in records)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", type=Path)
    print(json.dumps(register(parser.parse_args().queries), indent=2))
