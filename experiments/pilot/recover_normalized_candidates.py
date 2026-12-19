"""Find answer spans differing only in punctuation, spacing, case, or digits.

Matches remain candidates for manual review; they are not automatically approved.
"""

import json
import unicodedata
from collections import Counter
from pathlib import Path

from experiments.pilot.recover_date_candidates import question_flags
from experiments.pilot.sentence_passages import SENTENCE_BREAK

FOLDER = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"


def normalized_with_offsets(value):
    text = unicodedata.normalize("NFKC", value)
    key, offsets = [], []
    for index, char in enumerate(text):
        folded = str(unicodedata.digit(char)) if char.isdecimal() else char.casefold()
        for item in folded:
            if unicodedata.category(item)[0] in {"L", "M", "N"}:
                key.append(item)
                offsets.append(index)
    return text, "".join(key), offsets


def possible_normalized_passage(text, answers, limit=1400):
    text, context, offsets = normalized_with_offsets(text)
    for answer in answers:
        if not isinstance(answer, str) or len(answer) > limit:
            continue
        _, key, _ = normalized_with_offsets(answer)
        if len(key) < 5:
            continue
        position = context.find(key)
        if position < 0 or context.find(key, position + 1) >= 0:
            continue
        start, end = offsets[position], offsets[position + len(key) - 1] + 1
        spans, previous = [], 0
        for match in SENTENCE_BREAK.finditer(text):
            spans.append((previous, match.start()))
            previous = match.end()
        spans.append((previous, len(text)))
        covered = [i for i, (left, right) in enumerate(spans) if right > start and left < end]
        if not covered:
            continue
        first, last = covered[0], covered[-1]
        if spans[last][1] - spans[first][0] > limit:
            continue
        while first > 0 and spans[last][1] - spans[first - 1][0] <= limit:
            first -= 1
        return text[spans[first][0] : spans[last][1]]
    return None


def main():
    with (FOLDER / "sentence-passage-review-v2.jsonl").open(encoding="utf-8") as src:
        unmatched = {
            row["source_id"]
            for line in src
            if (row := json.loads(line))["source"] == "hindi_qa" and not row.get("passage")
        }
    if not unmatched:
        raise ValueError("No unmatched Hindi examples were found")
    counts = Counter(unmatched=len(unmatched))
    with (
        (FOLDER / "refined-candidates.jsonl").open(encoding="utf-8") as src,
        (FOLDER / "hindi-normalized-recovery-candidates.jsonl").open("x", encoding="utf-8") as dst,
    ):
        for line in src:
            row = json.loads(line)
            if row["source"] != "hindi_qa" or row["source_id"] not in unmatched:
                continue
            answers = row["metadata"].get("answer_spans", [])
            passage = possible_normalized_passage(row["text"], answers)
            if not passage:
                continue
            counts["possible_matches"] += 1
            dst.write(
                json.dumps(
                    {
                        "source": row["source"],
                        "source_id": row["source_id"],
                        "question": row["question"],
                        "passage": passage,
                        "answer_spans": answers,
                    "quality_flags": question_flags(row["question"]),
                        "status": "possible_match_manual_review_required",
                        "training_approved": False,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
