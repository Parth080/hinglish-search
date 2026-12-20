"""Prepare blinded local audit forms and summarize reviews without approving training data."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2/quality-sample-v2"
DIMENSIONS = ("language", "meaning", "context", "factual", "retrieval")
LABELS = {"pass", "fail", "uncertain", "not_applicable", "unreviewed"}
FIELDS = ("sample_id", "source", "source_id", "kind", "query", "positive", "reviewer_type", *DIMENSIONS, "notes")


def read_sample(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    ids = [row["sample_id"] for row in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError("Empty sample or duplicate sample IDs")
    return rows


def make_form(sample, output):
    """Reviewers see original material, not prior model or assistant decisions."""
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for row in sample:
            writer.writerow({**{key: row[key] for key in FIELDS[:6]}, "reviewer_type": "",
                             **{key: "unreviewed" for key in DIMENSIONS}, "notes": ""})


def summarize(sample, review_path):
    expected = {row["sample_id"]: row for row in sample}
    counts = defaultdict(Counter)
    reviewed = set()
    with review_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(FIELDS).issubset(reader.fieldnames):
            raise ValueError("Missing required columns")
        for row in reader:
            ident = row["sample_id"]
            if ident not in expected or ident in reviewed:
                raise ValueError("Unknown or duplicate sample ID")
            original = expected[ident]
            if any(row[key] != original[key] for key in FIELDS[1:6]):
                raise ValueError("Sample content or source was modified")
            reviewed.add(ident)
            labels = {dim: row[dim].strip().lower() for dim in DIMENSIONS}
            if any(label not in LABELS for label in labels.values()):
                raise ValueError("Invalid review label")
            kind = row["reviewer_type"].strip().lower()
            if kind not in {"", "human", "assistant"}:
                raise ValueError("Invalid reviewer type")
            if any(label != "unreviewed" for label in labels.values()) and not kind:
                raise ValueError("A reviewer type is required for completed dimensions")
            source = original["source"]
            counts[source][f"{kind or 'none'}_rows"] += 1
            for dim, label in labels.items():
                counts[source][f"{kind or 'none'}_{dim}_{label}"] += 1
    if reviewed != set(expected):
        raise ValueError("Review form is incomplete; preserve all sampled rows")
    return {"status": "descriptive_only", "sample_rows": len(sample),
            "note": "Labels are self-reported; this does not verify expertise or independence, "
                    "estimate source error rates, or approve data for training.",
            "sources": {source: dict(sorted(values.items())) for source, values in sorted(counts.items())}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("form", "summary"))
    parser.add_argument("--sample", type=Path, default=ROOT / "sample.jsonl")
    parser.add_argument("--form", type=Path, default=ROOT / "blinded-review.csv")
    args = parser.parse_args()
    rows = read_sample(args.sample)
    if args.action == "form":
        make_form(rows, args.form)
        print(f"Created {len(rows)} blank review rows; all are unreviewed.")
    else:
        print(json.dumps(summarize(rows, args.form), indent=2))


if __name__ == "__main__":
    main()
