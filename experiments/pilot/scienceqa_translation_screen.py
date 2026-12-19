"""Flag a few observed translation risks; unflagged rows still need review."""

import json
import re
from collections import Counter
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"


def flags(english, hindi):
    found = []
    if (
        re.search(r"\barms?\b", english, re.IGNORECASE)
        and re.search(r"\blegs?\b", english, re.IGNORECASE)
        and "हथियार" in hindi
    ):
        found.append("possible_arms_as_weapons")
    if re.search(
        r"\b(?:over|more than)\s+(?:a|one|\d+)\s+(?:day|week|month|year)s?\b",
        english,
        re.IGNORECASE,
    ) and not re.search(r"अधिक|ज़्यादा|ज्यादा|से ऊपर|ऊपर|कम से कम", hindi):
        found.append("possible_missing_comparison")
    if re.search(r"\bdown (?:the|a) hill\b", english, re.IGNORECASE) and not re.search(
        r"नीचे|उतर|ढलान", hindi
    ):
        found.append("possible_missing_downhill_direction")
    if re.search(r"\blight(?:ing)? (?:a|the) match\b", english, re.IGNORECASE) and (
        "मैच" in hindi and "माचिस" not in hindi
    ):
        found.append("possible_match_word_mistranslation")
    if re.search(r"\bin common\b", english, re.IGNORECASE) and "क्या आम है" in hindi:
        found.append("possibly_awkward_common_translation")
    if (
        re.search(
            r"\b(?:turn|turns|turning|turned) (?:brown|green|red|yellow|black|white)\b",
            english,
            re.IGNORECASE,
        )
        and "मोड़" in hindi
    ):
        found.append("possible_color_change_as_bending")
    if re.search(r"\bas\b[^\n]*\brode\b", english, re.IGNORECASE) and re.search(
        r"ऊर्जा[^\n]*(?:सवार|सवारी)", hindi
    ):
        found.append("possible_misattached_motion_clause")
    if re.search(
        r"\b(?:based on this information|this passage|this text|complete the statement)\b",
        english,
        re.IGNORECASE,
    ):
        found.append("may_require_question_context")
    return found


def main():
    counts = Counter()
    with (
        (FOLDER / "scienceqa-text-candidates.jsonl").open(encoding="utf-8") as src,
        (FOLDER / "scienceqa-translation-screen.jsonl").open("x", encoding="utf-8") as dst,
    ):
        for line in src:
            row = json.loads(line)
            found = flags(row["question_en"], row["question_hi"])
            counts["candidates"] += 1
            counts.update(found)
            dst.write(json.dumps({"source_id": row["source_id"], "flags": found}) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
