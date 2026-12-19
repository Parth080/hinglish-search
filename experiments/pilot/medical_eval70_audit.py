"""Prepare a review queue for the 70 generated medical pilot questions."""

import json
from collections import Counter
from pathlib import Path

from experiments.pilot.match_and_screen import index_questions, similar
from experiments.pilot.medical_quality import check
from experiments.pilot.passage_quality import flags as passage_flags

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
    exact = {normalize(q) for q in questions if q}
    sounds = {"".join(phonetic_tokens(q)) for q in questions if q}
    sets, index = index_questions(questions)
    if len(exact) < 1000:
        raise ValueError("Benchmark query registry incomplete")
    counts = Counter()
    with (FOLDER / "medical-eval70-review.jsonl").open("x", encoding="utf-8") as dst:
        for i in range(1, 11):
            result = json.loads((FOLDER / f"medical-eval70-result-{i:02d}.json").read_text())
            sources = {r["source_id"]: r for r in result["input"]}
            for row in result["questions"]:
                original = sources[row["id"]]
                generated = row.get("hinglish", "")
                issues = check(original["question"], generated)
                issues.extend(passage_flags(original["question"], original["passage"]))
                if (
                    normalize(generated) in exact
                    or "".join(phonetic_tokens(generated)) in sounds
                    or similar(generated, sets, index)
                ):
                    issues.append("benchmark_overlap")
                counts["total"] += 1
                counts["flagged" if issues else "unflagged"] += 1
                counts.update(issues)
                dst.write(
                    json.dumps(
                        {
                            "source_id": row["id"],
                            "question": original["question"],
                            "hinglish": generated,
                            "passage": original["passage"],
                            "flags": issues,
                            "review_status": "pending",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    (FOLDER / "medical-eval70-review-summary.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
