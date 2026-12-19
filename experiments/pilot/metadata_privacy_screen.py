"""Flag possible identifiers in free-text metadata without copying sensitive values."""

import json
from collections import Counter
from pathlib import Path

from experiments.pilot.clean_collection import PRIVATE

FOLDER = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"
FIELDS = ("answer_spans", "title", "focus", "choices")


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)


def matched_fields(metadata):
    return [
        field
        for field in FIELDS
        if any(PRIVATE.search(text) for text in strings(metadata.get(field)))
    ]


def main():
    counts = Counter()
    with (
        (FOLDER / "refined-candidates.jsonl").open(encoding="utf-8") as src,
        (FOLDER / "metadata-privacy-screen.jsonl").open("x", encoding="utf-8") as dst,
    ):
        for line in src:
            row = json.loads(line)
            counts["candidates"] += 1
            found = matched_fields(row.get("metadata") or {})
            if found:
                counts["flagged"] += 1
                counts.update(found)
                dst.write(
                    json.dumps(
                        {"source": row["source"], "source_id": row["source_id"], "fields": found}
                    )
                    + "\n"
                )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
