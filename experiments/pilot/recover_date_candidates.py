"""Find possible date matches in unmatched Hindi QA rows for manual review.

Sharing a year does not establish that a sentence answers the question.
"""

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from experiments.pilot.sentence_passages import SENTENCE_BREAK

FOLDER = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"
DATE_QUESTION = re.compile(r"कब|किस वर्ष|कौन\s*से वर्ष|किस साल|कौन\s*से साल|किस तारीख")
YEAR = re.compile(r"(?<!\d)(?:1[5-9]\d{2}|20\d{2})(?!\d)")
PRONOUN_START = re.compile(
    r"^(?:वे|वह|उन्हें|उन्होंने|उनका|उनकी|उनके|उसे|उसका|उसकी|उसके|इन्हें|इन्होंने|इनका|इनकी|इनके)(?:\s|$)"
)
PASSAGE_REFERENCE = re.compile(r"इस (?:पाठ|अनुच्छेद|पैराग्राफ)|दिए गए (?:पाठ|अंश)")


def ascii_digits(text):
    return "".join(str(unicodedata.digit(c)) if c.isdecimal() else c for c in text)


def question_flags(question):
    flags = []
    if PRONOUN_START.search(question.strip()):
        flags.append("possibly_missing_subject")
    if PASSAGE_REFERENCE.search(question):
        flags.append("references_a_passage")
    return flags


def possible_date_sentence(question, text, answers, limit=1400):
    if (
        not DATE_QUESTION.search(question)
        or len(question.split()) < 4
        or question.count("?") > 1
        or re.search(r"(?:^|[\s,])(?:और|तथा|एवं)(?=$|[\s,])", question)
        or re.search(r"कहाँ|कहां|किस शहर|किसने|क्यों|कितने|कितनी", question)
    ):
        return None
    years = {y for a in answers if isinstance(a, str) for y in YEAR.findall(ascii_digits(a))}
    if len(years) != 1:
        return None
    if any(re.search(r"नहीं|नहीँ|नही", a) for a in answers if isinstance(a, str)):
        return None
    year = next(iter(years))
    sentences = [s.strip() for s in SENTENCE_BREAK.split(text) if s.strip()]
    matches = [i for i, s in enumerate(sentences) if year in YEAR.findall(ascii_digits(s))]
    if len(matches) != 1 or len(sentences[matches[0]]) > limit:
        return None
    index = matches[0]
    answer_numbers = {
        n for answer in answers if isinstance(answer, str) for n in re.findall(r"\d+", ascii_digits(answer))
    }
    sentence_numbers = set(re.findall(r"\d+", ascii_digits(sentences[index])))
    if not answer_numbers.issubset(sentence_numbers):
        return None
    left = index
    while left > 0 and index - left < 2:
        window = " ".join(sentences[left - 1 : index + 1])
        if len(window) > limit:
            break
        left -= 1
    return " ".join(sentences[left : index + 1])


def main():
    unmatched = set()
    with (FOLDER / "sentence-passage-review-v2.jsonl").open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            if row["source"] == "hindi_qa" and not row.get("passage"):
                unmatched.add(row["source_id"])
    if not unmatched:
        raise ValueError("No unmatched Hindi examples were found")
    counts = Counter(unmatched=len(unmatched))
    with (
        (FOLDER / "refined-candidates.jsonl").open(encoding="utf-8") as src,
        (FOLDER / "hindi-date-recovery-candidates.jsonl").open("x", encoding="utf-8") as dst,
    ):
        for line in src:
            row = json.loads(line)
            if row["source"] != "hindi_qa" or row["source_id"] not in unmatched:
                continue
            answers = row["metadata"].get("answer_spans", [])
            sentence = possible_date_sentence(row["question"], row["text"], answers)
            if not sentence:
                continue
            counts["possible_matches"] += 1
            result = {
                "source": row["source"],
                "source_id": row["source_id"],
                "question": row["question"],
                "passage": sentence,
                "answer_spans": answers,
                "quality_flags": question_flags(row["question"]),
                "status": "possible_match_manual_review_required",
                "training_approved": False,
            }
            dst.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
