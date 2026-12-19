"""Select whole-sentence passages containing the source answer when possible."""

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"
SENTENCE_BREAK = re.compile(r"(?<=[.!?।])\s+")


def passage(text, answers, limit=1400):
    spans = []
    start = 0
    for match in SENTENCE_BREAK.finditer(text):
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    for answer in answers:
        if not isinstance(answer, str):
            continue
        answer = " ".join(unicodedata.normalize("NFKC", answer).split())
        if not answer:
            continue
        pos = text.find(answer)
        if pos < 0:
            continue
        end = pos + len(answer)
        covered = [i for i, (a, b) in enumerate(spans) if b > pos and a < end]
        if not covered:
            continue
        left, right = covered[0], covered[-1]
        if spans[right][1] - spans[left][0] > limit:
            continue
        while left > 0 and spans[right][1] - spans[left - 1][0] <= limit:
            left -= 1
        while right + 1 < len(spans) and spans[right + 1][1] - spans[left][0] <= limit:
            right += 1
        return text[spans[left][0] : spans[right][1]]
    return None


def main():
    counts = Counter()
    with (
        (ROOT / "refined-candidates.jsonl").open(encoding="utf-8") as src,
        (ROOT / "sentence-passage-review-v2.jsonl").open("x", encoding="utf-8") as dst,
    ):
        for line in src:
            row = json.loads(line)
            if row["kind"] != "context_qa":
                continue
            text = passage(row["text"], row["metadata"].get("answer_spans", []))
            counts["matched" if text else "needs_review"] += 1
            dst.write(
                json.dumps(
                    {
                        "source": row["source"],
                        "source_id": row["source_id"],
                        "question": row["question"],
                        "passage": text,
                        "answer_spans": row["metadata"].get("answer_spans", []),
                        "status": "manual_review_required",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    (ROOT / "sentence-passage-summary-v2.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
