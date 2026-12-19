"""Flag medical candidate passages that need targeted expert review.

Flags are incomplete heuristics. A row without flags is not approved for training.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from experiments.pilot.clean_collection import PRIVATE

FOLDER = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"
RULES = {
    "treatment_or_medication": r"\b(?:treat(?:ment|ments|ed)?|therap(?:y|ies)|medic(?:ine|ines|ation|ations)|drug|drugs)\b|इलाज|उपचार|दवा|औषधि|चिकित्सा",
    "possible_time_sensitive_claim": r"\b(?:no cure|no effective treatment|no specific treatment|currently|standard treatment)\b|कोई इलाज नहीं|इलाज नहीं|कोई उपचार नहीं|लाइलाज|असाध्य|वर्तमान में|फिलहाल",
    "urgent_or_vulnerable_context": r"\b(?:emergency|urgent|immediate(?:ly)?|unconscious|coma|newborns?|infants?|pregnan\w*|fetus|foetus)\b|आपातकाल|तुरंत|फौरन|गर्भवती|गर्भावस्था|नवजात|शिशु|बेहोश",
    "numeric_medical_claim": r"\b\d+(?:\.\d+)?\s*(?:percent\b|%|mg\b|mcg\b|°f\b|प्रतिशत|मिलीग्राम)",
}


def flags(question, passage):
    text = f"{question} {passage}"
    found = [name for name, pattern in RULES.items() if re.search(pattern, text, re.IGNORECASE)]
    if PRIVATE.search(text):
        found.append("possible_contact_or_identifier")
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("templates", "hindi"), default="templates")
    args = parser.parse_args()
    source_name = (
        "medical-template-review-v2.jsonl"
        if args.source == "templates"
        else "refined-candidates.jsonl"
    )
    output_name = (
        "medical-risk-screen.jsonl"
        if args.source == "templates"
        else "hindi-medical-risk-screen.jsonl"
    )
    counts = Counter()
    with (
        (FOLDER / source_name).open(encoding="utf-8") as src,
        (FOLDER / output_name).open("x", encoding="utf-8") as dst,
    ):
        for line in src:
            row = json.loads(line)
            if args.source == "hindi" and row["source"] != "hindi_medical":
                continue
            found = flags(
                row["question"], row["passage"] if args.source == "templates" else row["text"]
            )
            counts["candidates"] += 1
            counts.update(found)
            dst.write(json.dumps({"source_id": row["source_id"], "flags": found}) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
