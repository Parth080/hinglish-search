"""Flag support answers that may not answer the question; preserve candidates for review."""

import json
import re
from collections import Counter
from pathlib import Path

from experiments.pilot.medical_quality import PROFANITY

ROOT = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"
REFUSAL = re.compile(
    r"unable to assist|cannot assist|can't assist|cannot provide|unable to provide", re.IGNORECASE
)
DETAILS = re.compile(
    r"provide (?:me |us )?(?:with )?(?:some |more |additional |the |specific )?(?:information|details)|(?:more|additional|specific) (?:information|details)",
    re.IGNORECASE,
)
SENSITIVE_TERMS = re.compile(
    r"\b(?:contact details|email address|phone number|card number|cvv|password|account number|otp)\b",
    re.IGNORECASE,
)
ASKS_USER = re.compile(r"\bplease provide\b", re.IGNORECASE)


def flags(text, question=""):
    found = []
    if REFUSAL.search(text):
        found.append("possible_refusal")
    if DETAILS.search(text):
        found.append("requests_information")
    if len(text.split()) < 40:
        found.append("short_response")
    if PROFANITY.search(question):
        found.append("question_profanity")
    if SENSITIVE_TERMS.search(text):
        found.append("mentions_sensitive_details")
    if ASKS_USER.search(text):
        found.append("asks_user_to_provide")
    return found


def main():
    counts = Counter()
    with (
        (ROOT / "refined-candidates.jsonl").open(encoding="utf-8") as src,
        (ROOT / "support-review-pool-v3.jsonl").open("x", encoding="utf-8") as dst,
    ):
        for line in src:
            row = json.loads(line)
            if row["source"] not in {"bitext_banking", "bitext_support"}:
                continue
            found = flags(row["text"], row["question"])
            counts["total"] += 1
            counts["flagged" if found else "unflagged"] += 1
            counts.update(found)
            row["quality_flags"] = found
            row["status"] = "manual_review_required"
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
    (ROOT / "support-summary-v3.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
