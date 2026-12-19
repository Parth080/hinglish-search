"""Audit generated pilot questions against deterministic quality and benchmark checks."""

import json
from collections import Counter
from pathlib import Path

from experiments.pilot.clean_collection import PLACEHOLDER, PRIVATE
from experiments.pilot.match_and_screen import index_questions, similar
from experiments.pilot.medical_quality import check

from hinglish_search.gen.clean import load_protected_texts
from hinglish_search.text import normalize, phonetic_tokens

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "data/train/code-clean-v2"


def main():
    protected = load_protected_texts(public_benchmarks=True)
    questions = [q for values in protected.values() for q in values]
    for base in (ROOT / "data/proxy", ROOT.parent / "data/proxy"):
        for path in base.rglob("queries.jsonl"):
            with path.open(encoding="utf-8") as stream:
                questions.extend(json.loads(line).get("text", "") for line in stream)
    sets, index = index_questions(questions)
    exact = {normalize(q) for q in questions if q}
    sounds = {"".join(phonetic_tokens(q)) for q in questions if q}
    if len(exact) < 1000:
        raise ValueError("Missing benchmark questions")
    counts = Counter()
    out = FOLDER / "medical-eval-28-audit.jsonl"
    with out.open("x", encoding="utf-8") as stream:
        for i in range(1, 5):
            result = json.loads((FOLDER / f"medical-eval-result-{i}.json").read_text())
            inputs = {row["source_id"]: row for row in result["input"]}
            for generated in result["questions"]:
                row = inputs[generated["id"]]
                text = generated.get("hinglish", "")
                flags = check(row["question"], text)
                if isinstance(text, str):
                    if PRIVATE.search(text) or PLACEHOLDER.search(text):
                        flags.append("privacy_or_placeholder")
                    if normalize(text) in exact or "".join(phonetic_tokens(text)) in sounds:
                        flags.append("benchmark_exact_or_phonetic")
                    elif similar(text, sets, index):
                        flags.append("benchmark_token_overlap")
                counts["total"] += 1
                counts["flagged" if flags else "unflagged"] += 1
                counts.update(flags)
                stream.write(
                    json.dumps(
                        {
                            "source_id": row["source_id"],
                            "question": row["question"],
                            "hinglish": text,
                            "flags": flags,
                            "status": "manual_review_required",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    (FOLDER / "medical-eval-28-audit-summary.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
