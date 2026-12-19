"""Remove exact text matches with available benchmark queries and passages."""

import json
from collections import Counter
from pathlib import Path

from hinglish_search.gen.clean import load_protected_texts
from hinglish_search.text import normalize

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/train/code-clean-v2/candidates.jsonl"
OUTPUT = ROOT / "data/train/code-clean-v2/exact-screened.jsonl"


def main():
    protected = load_protected_texts(public_benchmarks=True)
    texts = {normalize(text) for values in protected.values() for text in values if text}
    for base in (ROOT / "data/proxy", ROOT.parent / "data/proxy"):
        for path in base.rglob("queries.jsonl"):
            for line in path.open(encoding="utf-8"):
                row = json.loads(line)
                if row.get("text"):
                    texts.add(normalize(row["text"]))
        for path in base.rglob("docs.jsonl"):
            for line in path.open(encoding="utf-8"):
                row = json.loads(line)
                for field in ("text", "title"):
                    if row.get(field):
                        texts.add(normalize(row[field]))
    if len(texts) < 1000:
        raise ValueError("Benchmark registry is incomplete")
    counts = Counter()
    with SOURCE.open(encoding="utf-8") as src, OUTPUT.open("x", encoding="utf-8") as dst:
        for line in src:
            row = json.loads(line)
            if any(normalize(value) in texts for value in (row["question"], row["text"]) if value):
                counts["exact_matches"] += 1
            else:
                dst.write(line)
                counts["remaining"] += 1
    counts["protected_strings"] = len(texts)
    (OUTPUT.parent / "screen-summary.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
