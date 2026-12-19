"""Flag questions that may depend on another passage or an unnamed subject.

The pronoun rule cannot resolve referents and can flag self-contained questions.
"""

import json
import re
from collections import Counter
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"
ENGLISH_PRONOUN = re.compile(
    r"\b(?:he|she|they|him|her|his|hers|their|theirs|it|its)\b", re.IGNORECASE
)
ENGLISH_CONTEXT = re.compile(
    r"\b(?:(?:this|the|above) (?:passage|paragraph|excerpt|text)|according to the (?:passage|paragraph|text))\b",
    re.IGNORECASE,
)
HINDI_PRONOUN = re.compile(
    r"(?<![\w\u0900-\u097f])(?:वह|वे|उसने|उन्होंने|उनका|उनकी|उनके|उसे|उसका|उसकी|उसके|इन्हें|इन्होंने|इनका|इनकी|इनके)(?![\w\u0900-\u097f])"
)
HINDI_CONTEXT = re.compile(r"इस (?:पाठ|अनुच्छेद|पैराग्राफ)|दिए गए (?:पाठ|अंश)|पाठ के आधार")


def flags(question):
    result = []
    if ENGLISH_PRONOUN.search(question) or HINDI_PRONOUN.search(question):
        result.append("possibly_unnamed_subject")
    if ENGLISH_CONTEXT.search(question) or HINDI_CONTEXT.search(question):
        result.append("references_external_passage")
    return result


def main():
    counts = Counter()
    with (
        (FOLDER / "sentence-passage-review-v2.jsonl").open(encoding="utf-8") as src,
        (FOLDER / "context-question-screen.jsonl").open("x", encoding="utf-8") as dst,
    ):
        for line in src:
            row = json.loads(line)
            found = flags(row["question"])
            counts["candidates"] += 1
            if found:
                counts["flagged"] += 1
                counts.update(found)
                dst.write(
                    json.dumps(
                        {"source": row["source"], "source_id": row["source_id"], "flags": found}
                    )
                    + "\n"
                )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
