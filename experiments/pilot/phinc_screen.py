"""Flag PHINC translation pairs for review; do not approve or discard them."""

import json
import re
from collections import Counter
from pathlib import Path

from experiments.pilot.medical_quality import PROFANITY

from hinglish_search.text import normalize

FOLDER = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"
QUESTION = re.compile(
    r"\?|\b(?:kya|kyun|kyu|kaise|kaisa|kaisi|kab|kahan|kidhar|kis|kaun|kitna|kitni|kitne|what|why|how|when|where|who)\b|क्या|कैसे|कब|कहाँ|कौन|कितन",
    re.IGNORECASE,
)
PERSONAL = re.compile(
    r"\b(?:i|me|my|mine|mujhe|mujhko|mera|meri|mere|hum|hamara|hamari)\b|मैं|मुझे|मेरा|मेरी|हमारा",
    re.IGNORECASE,
)
POSSIBLE_PROFANITY = re.compile(r"\b(?:chutiy\w*|chutyap\w*|gaand\w*)\b", re.IGNORECASE)


def flags(hinglish, english):
    result = []
    if not QUESTION.search(hinglish):
        result.append("no_obvious_question_cue")
    if PERSONAL.search(hinglish) or PERSONAL.search(english):
        result.append("first_person_context")
    if "#" in hinglish or "#" in english:
        result.append("social_hashtag")
    if re.search(r"\bkal\b", hinglish, re.IGNORECASE) and re.search(
        r"\b(?:yesterday|tomorrow)\b", english, re.IGNORECASE
    ):
        result.append("ambiguous_kal_time")
    if normalize(hinglish) == normalize(english):
        result.append("identical_source_and_translation")
    if PROFANITY.search(hinglish) or POSSIBLE_PROFANITY.search(hinglish):
        result.append("possible_profanity")
    return result


def main():
    counts = Counter()
    with (
        (FOLDER / "refined-candidates.jsonl").open(encoding="utf-8") as src,
        (FOLDER / "phinc-screen.jsonl").open("x", encoding="utf-8") as dst,
    ):
        for line in src:
            row = json.loads(line)
            if row["source"] != "phinc":
                continue
            found = flags(row["question"], row["text"])
            counts["candidates"] += 1
            counts.update(found)
            dst.write(json.dumps({"source_id": row["source_id"], "flags": found}) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
