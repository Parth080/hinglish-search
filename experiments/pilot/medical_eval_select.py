"""Select a deterministic medical generation evaluation, grouped by source page."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from experiments.pilot.medical_quality import CONDITION_PATTERNS

ROOT = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-category", type=int, default=4, choices=[4, 10])
    parser.add_argument("--output", type=Path, default=ROOT / "medical-eval-28.json")
    args = parser.parse_args()
    existing = set()
    for filename in (
        "medical-pilot-input.json",
        "medical-pilot-diverse.json",
        "medical-pilot-eight.json",
        "medical-pilot-fresh.json",
        "medical-pilot-child.json",
    ):
        for row in json.loads((ROOT / filename).read_text(encoding="utf-8")):
            existing.add(row["source_id"].split("#", 1)[0])
    previous = ROOT / "medical-eval-28.json"
    if args.per_category != 4 and previous.exists():
        existing.update(
            row["source_id"].split("#", 1)[0] for row in json.loads(previous.read_text())
        )
    buckets = {i: [] for i in (0, 1, 2, 3, 4, 5, 7)}
    with (ROOT / "medical-review-pool.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["source_id"].split("#", 1)[0] in existing or len(row["question"]) > 150:
                continue
            for i, bucket in buckets.items():
                if re.match(CONDITION_PATTERNS[i], row["question"].strip(), re.IGNORECASE):
                    bucket.append(row)
                    break
    selected, pages, counts = [], set(), Counter()
    for i, candidates in buckets.items():
        candidates.sort(
            key=lambda row: hashlib.sha256(
                ("medical-eval-2026" + row["source_id"]).encode()
            ).digest()
        )
        for row in candidates:
            page = row["source_id"].split("#", 1)[0]
            if page not in pages:
                pages.add(page)
                selected.append(row)
                counts[i] += 1
            if counts[i] == args.per_category:
                break
        if counts[i] != args.per_category:
            raise ValueError(f"Insufficient unique pages for type {i}")
    target = args.output
    with target.open("x", encoding="utf-8") as stream:
        json.dump(selected, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("Selected", len(selected), "unseen source pages in", len(buckets), "question categories")


if __name__ == "__main__":
    main()
