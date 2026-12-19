"""Record obvious observed errors and benchmark flags in the 70-item pilot."""

import json
from collections import Counter
from pathlib import Path

from experiments.pilot.general_quality import check
from experiments.pilot.match_and_screen import index_questions, similar

from hinglish_search.gen.clean import load_protected_texts
from hinglish_search.text import normalize, phonetic_tokens

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "data/train/code-clean-v2"
# These examples were inspected manually; all other rows still require independent review.
OBSERVED_ERRORS = {
    "What angel, according to Muslim tradition, ordered Muhammad to order a siege on the Banu Qurayza?": "nested order simplified",
    "Who came in fourth in the 2013 Open World Taekwondo Challenge Cup?": "fourth and fourteen are mixed",
    "Where is Rick Mercer from?": "narrows location to country",
    "Who was responsible for getting BYU acknowledged as an official university?": "causing recognition becomes acknowledging it",
    "What is some other annual events held in Houston?": "what events becomes where events",
    "What originally covered the east coast of the Appalachians?": "covering is reduced to being there",
    "When did Harper Lee begin refusing interviews and questions about the book?": "when becomes where and refusal changes",
    "When was the release preview set to expire?": "scheduled expiration becomes actual expiration",
    "Who recieved the first transatlantic wireless transmission?": "receiving changes to a different action",
}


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
        raise ValueError("Benchmark query registry incomplete")
    counts = Counter()
    with (FOLDER / "general-eval70-review-v2.jsonl").open("x", encoding="utf-8") as out:
        for i in range(1, 11):
            result = json.loads((FOLDER / f"general-eval70-result-{i:02d}.json").read_text())
            originals = {row["source_id"]: row for row in result["input"]}
            for item in result["questions"]:
                source = originals[item["id"]]
                text = item.get("hinglish", "")
                flags = check(source["question"], text, answers=source.get("answer_spans", []))
                if (
                    normalize(text) in exact
                    or "".join(phonetic_tokens(text)) in sounds
                    or similar(text, sets, index)
                ):
                    flags.append("benchmark_overlap")
                error = OBSERVED_ERRORS.get(source["question"])
                counts["total"] += 1
                counts["obvious_meaning_error"] += bool(error)
                counts["automatically_flagged"] += bool(flags)
                counts["meaning_error_missed_by_checks"] += bool(error and not flags)
                out.write(
                    json.dumps(
                        {
                            "source_id": item["id"],
                            "question": source["question"],
                            "hinglish": text,
                            "passage": source["passage"],
                            "flags": flags,
                            "observed_error": error,
                            "review_status": "needs_independent_review",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    (FOLDER / "general-eval70-review-summary-v2.json").write_text(
        json.dumps(counts, indent=2) + "\n"
    )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
