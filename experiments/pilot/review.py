"""Prepare a local Bitext review queue; it is not a training dataset."""

import argparse
import csv
import json
import re
from pathlib import Path

from experiments.pilot.sources import SOURCES, inspect


def flags(question, response):
    found = []
    if re.search(r"\{\{.*?\}\}", response):
        found.append("response_placeholder")
    if re.search(
        r"(?i)\b(order|account|card|transaction|tracking|reference)\s+(number|id)\b", response
    ):
        found.append("response_mentions_identifier")
    if re.search(r"(?i)\b(amex|amazon|visa|mastercard|paypal)\b", question):
        found.append("question_mentions_brand")
    if len(response.split()) < 40:
        found.append("short_response")
    return found


def build_queue(sample, sources):
    """Join sample references to verified source records; fail on inconsistent provenance."""
    wanted = {}
    for row in sample:
        name, record = row["source"], row["record"]
        if (
            name not in sources
            or not isinstance(record, int)
            or isinstance(record, bool)
            or record < 1
        ):
            raise ValueError("Invalid source reference")
        key = (name, record)
        if key in wanted:
            raise ValueError("Duplicate source reference")
        wanted[key] = row
    matched = {}
    for name, records in sources.items():
        for number, original in enumerate(records, 1):
            key = (name, number)
            if key not in wanted:
                continue
            row = wanted[key]
            if (
                row["question"] != original["instruction"].strip()
                or row["intent"] != original["intent"].strip()
            ):
                raise ValueError(f"Source mismatch: {name} record {number}")
            response = original["response"].strip()
            matched[key] = {
                **row,
                "original_response": response,
                "flags": flags(row["question"], response),
                "review_status": "pending",
                "review_notes": "",
            }
    if len(matched) != len(wanted):
        raise ValueError("A sample source record was not found")
    return [matched[(row["source"], row["record"])] for row in sample]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data/external/candidates/bitext",
    )
    args = parser.parse_args()
    root = args.root
    sample = [
        json.loads(line)
        for line in (root / "review.jsonl").read_text().splitlines()
        if line.strip()
    ]
    records = {}
    for name, source in SOURCES.items():
        inspect(source, root)
        if any(row["source"] == name and row.get("sha256") != source.digest for row in sample):
            raise ValueError(f"Sample fingerprint mismatch: {name}")
        with (root / source.filename).open(encoding="utf-8-sig", newline="") as stream:
            records[name] = list(csv.DictReader(stream))
    queue = build_queue(sample, records)
    output = root / "review-queue.jsonl"
    with output.open("x", encoding="utf-8") as stream:
        for row in queue:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Prepared {len(queue)} pending reviews in {output}; no training data created.")


if __name__ == "__main__":
    main()
