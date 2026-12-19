"""Flag time-sensitive passages for review without deciding their accuracy."""

import json
import re
from collections import Counter
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"
TIME_SENSITIVE = re.compile(
    r"\b(?:currently|presently|at present|as of|under construction|"
    r"is constructing|are constructing|is being built|are being built|"
    r"due to become|scheduled to|will be|will become)\b",
    re.IGNORECASE,
)
HINDI_TIME_SENSITIVE = re.compile(
    r"वर्तमान में|वर्तमान समय|फिलहाल|अभी|आजकल|इन दिनों|निर्माणाधीन|"
    r"बनाया जा रहा|बनाई जा रही|अगले साल|अगले वर्ष|(?:19|20)\d{2}\s*तक"
)


def needs_review(question, passage):
    text = f"{question} {passage}"
    return bool(TIME_SENSITIVE.search(text) or HINDI_TIME_SENSITIVE.search(text))


def main():
    counts = Counter()
    with (
        (FOLDER / "sentence-passage-review-v2.jsonl").open(encoding="utf-8") as src,
        (FOLDER / "freshness-screen.jsonl").open("x", encoding="utf-8") as dst,
    ):
        for line in src:
            row = json.loads(line)
            counts["candidates"] += 1
            if needs_review(row["question"], row.get("passage", "")):
                counts["flagged"] += 1
                dst.write(json.dumps({"source": row["source"], "source_id": row["source_id"]}) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
