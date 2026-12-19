"""Flag medical candidate passages that need targeted expert review.

Flags are incomplete heuristics. A row without flags is not approved for training.
"""

import json
import re
from collections import Counter
from pathlib import Path

from experiments.pilot.clean_collection import PRIVATE

FOLDER = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"
RULES = {
    "treatment_or_medication": r"\b(?:treat(?:ment|ments|ed)?|therap(?:y|ies)|medic(?:ine|ines|ation|ations)|drug|drugs)\b",
    "possible_time_sensitive_claim": r"\b(?:no cure|no effective treatment|no specific treatment|currently|standard treatment)\b",
    "urgent_or_vulnerable_context": r"\b(?:emergency|urgent|immediate(?:ly)?|unconscious|coma|newborns?|infants?|pregnan\w*|fetus|foetus)\b",
    "numeric_medical_claim": r"\b\d+(?:\.\d+)?\s*(?:percent\b|%|mg\b|mcg\b|°f\b)",
}


def flags(question, passage):
    text = f"{question} {passage}"
    found = [name for name, pattern in RULES.items() if re.search(pattern, text, re.IGNORECASE)]
    if PRIVATE.search(text):
        found.append("possible_contact_or_identifier")
    return found


def main():
    counts = Counter()
    with (
        (FOLDER / "medical-template-review-v2.jsonl").open(encoding="utf-8") as src,
        (FOLDER / "medical-risk-screen.jsonl").open("x", encoding="utf-8") as dst,
    ):
        for line in src:
            row = json.loads(line)
            found = flags(row["question"], row["passage"])
            counts["candidates"] += 1
            counts.update(found)
            dst.write(json.dumps({"source_id": row["source_id"], "flags": found}) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
