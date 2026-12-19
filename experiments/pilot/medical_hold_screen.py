"""Propagate local medical holds to other questions from the same source page."""

import json
from collections import Counter
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"


def source_page(source_id):
    """MedQuAD question IDs end with a page-local fragment."""
    return source_id.split("#", 1)[0]


def screen(rows, holds):
    held_pages = {source_page(row["source_id"]) for row in holds}
    for row in rows:
        yield {
            "source_id": row["source_id"],
            "source_page_on_hold": source_page(row["source_id"]) in held_pages,
            "training_approved": False,
        }


def main():
    def read(name):
        with (FOLDER / name).open(encoding="utf-8") as src:
            return [json.loads(line) for line in src]

    holds = read("medical-source-hold.jsonl")
    rows = read("medical-template-review-v2.jsonl")
    if not holds or not rows:
        raise ValueError("Source candidates and local holds must both be present")
    results = list(screen(rows, holds))
    target = FOLDER / "medical-page-hold-screen.jsonl"
    with target.open("x", encoding="utf-8") as dst:
        for row in results:
            dst.write(json.dumps(row) + "\n")
    counts = Counter("held" if row["source_page_on_hold"] else "not_page_held" for row in results)
    print(json.dumps({"candidates": len(results), **counts}))


if __name__ == "__main__":
    main()
