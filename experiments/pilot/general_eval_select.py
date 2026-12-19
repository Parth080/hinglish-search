"""Select 70 unseen general-knowledge questions for a controlled pilot."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"


def main():
    previous = set()
    for name in (
        "general-squad-eight.json",
        "general-squad-fresh.json",
        "general-squad-literal-holdout.json",
    ):
        previous.update(r["source_id"] for r in json.loads((ROOT / name).read_text()))
    buckets = {word: [] for word in ("what", "who", "where", "when", "how")}
    with (ROOT / "sentence-passage-review-v2.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["source"] != "squad_train" or row["source_id"] in previous or not row["passage"]:
                continue
            match = re.match(r"^(what|who|where|when|how)\b", row["question"], re.IGNORECASE)
            if match and 5 <= len(row["question"].split()) <= 16:
                buckets[match.group(1).lower()].append(row)
    selected, passages, counts = [], set(), Counter()
    for word, choices in buckets.items():
        choices.sort(
            key=lambda r: hashlib.sha256(("general-eval-70" + r["source_id"]).encode()).digest()
        )
        for row in choices:
            key = hashlib.sha256(row["passage"].encode()).hexdigest()
            if key not in passages:
                passages.add(key)
                selected.append(row)
                counts[word] += 1
            if counts[word] == 14:
                break
        if counts[word] != 14:
            raise ValueError("Insufficient distinct passages")
    with (ROOT / "general-eval-70.json").open("x", encoding="utf-8") as stream:
        json.dump(selected, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("Prepared", len(selected), "questions across five types")


if __name__ == "__main__":
    main()
