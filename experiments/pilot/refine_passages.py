"""Improve answer-span matching; leave ambiguous cases for review."""

import json
import unicodedata
from collections import Counter
from pathlib import Path

from experiments.pilot.match_and_screen import match_passage

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "data/train/code-clean-v2"


def find_passage(text, spans):
    normalized = [" ".join(unicodedata.normalize("NFKC", s).split()) for s in spans if isinstance(s, str)]
    passage = match_passage(text, normalized)
    if passage:
        return passage, "normalized_exact"
    # Casefold can change character lengths, so only use it when lengths agree.
    folded = text.casefold()
    if len(folded) != len(text):
        return None, "unmatched"
    for span in normalized:
        if not span or len(span) > 1400 or len(span.casefold()) != len(span):
            continue
        pos = folded.find(span.casefold())
        if pos >= 0:
            start = max(0, pos - (1400 - len(span)) // 2)
            end = min(len(text), start + 1400)
            start = max(0, end - 1400)
            return text[start:end], "case_insensitive"
    return None, "unmatched"


def main():
    stats = Counter()
    with (FOLDER / "review-candidates.jsonl").open(encoding="utf-8") as src, (
        FOLDER / "refined-candidates.jsonl"
    ).open("x", encoding="utf-8") as dst:
        for line in src:
            row = json.loads(line)
            if row["kind"] == "context_qa" and "answer_containing_passage" not in row:
                passage, reason = find_passage(row["text"], row["metadata"].get("answer_spans", []))
                stats[reason] += 1
                if passage:
                    row["answer_containing_passage"] = passage
                    row["match_method"] = reason
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
    (FOLDER / "refinement-summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
