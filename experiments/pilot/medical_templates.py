"""Create conservative, template-based medical query candidates for review."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from experiments.pilot.match_and_screen import index_questions, similar
from experiments.pilot.medical_quality import CONDITION_PATTERNS, check
from experiments.pilot.passage_quality import flags as passage_flags

from hinglish_search.gen.clean import load_protected_texts
from hinglish_search.text import normalize, phonetic_tokens

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "data/train/code-clean-v2"
TEMPLATES = {
    0: ("{c} kya hai?", "kya hai {c}?"),
    1: ("{c} ke lakshan kya hain?", "{c} ke symptoms kya hain?"),
    2: ("{c} ki wajah kya hai?", "{c} ka cause kya hai?"),
    3: ("{c} ka ilaaj kya hai?", "{c} ke treatments kya hain?"),
    4: ("{c} ka risk kis ko hai?", "kis ko {c} ka risk hai?"),
    5: ("{c} ko diagnose kaise karein?", "{c} ka diagnosis kaise hota hai?"),
    7: ("{c} se kitne log affected hain?", "{c} mein kitne log affected hain?"),
}


def template(question, identifier):
    for category, options in TEMPLATES.items():
        match = re.match(CONDITION_PATTERNS[category], question.strip(), re.IGNORECASE)
        if match:
            condition = match.group(1).strip().strip("?").strip()
            if not condition:
                return None
            index = hashlib.sha256(identifier.encode()).digest()[0] % len(options)
            return options[index].format(c=condition)
    return None


def main():
    protected = load_protected_texts(public_benchmarks=True)
    questions = [q for values in protected.values() for q in values if q]
    for base in (ROOT / "data/proxy", ROOT.parent / "data/proxy"):
        for path in base.rglob("queries.jsonl"):
            with path.open(encoding="utf-8") as stream:
                questions.extend(json.loads(line).get("text", "") for line in stream)
    exact = {normalize(q) for q in questions if q}
    sounds = {"".join(phonetic_tokens(q)) for q in questions if q}
    sets, index = index_questions(questions)
    if len(exact) < 1000:
        raise ValueError("Incomplete benchmark registry")
    counts = Counter()
    seen = set()
    with (
        (FOLDER / "medical-review-pool.jsonl").open(encoding="utf-8") as src,
        (FOLDER / "medical-template-review-v2.jsonl").open("x", encoding="utf-8") as dst,
    ):
        for line in src:
            row = json.loads(line)
            counts["input"] += 1
            if passage_flags(row["question"], row["passage"]):
                counts["passage_flags"] += 1
                continue
            generated = template(row["question"], row["source_id"])
            if not generated or check(row["question"], generated):
                counts["unsupported_or_flagged"] += 1
                continue
            if (
                normalize(generated) in exact
                or "".join(phonetic_tokens(generated)) in sounds
                or similar(generated, sets, index)
            ):
                counts["benchmark_overlap"] += 1
                continue
            key = (normalize(generated), normalize(row["passage"]))
            if key in seen:
                counts["duplicate"] += 1
                continue
            seen.add(key)
            row["hinglish"] = generated
            row["generation_method"] = "deterministic_template"
            row["status"] = "manual_and_medical_review_required"
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts["candidates"] += 1
    (FOLDER / "medical-template-summary-v2.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
