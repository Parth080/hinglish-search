"""Verify translated ScienceQA provenance against pinned official metadata.

Alignment does not approve data for training or supply missing image content.
"""

import ast
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/external/candidates/scienceqa_hindi"
OUTPUT = ROOT / "data/train/code-clean-v2/scienceqa-original-alignment.jsonl"
SHA256 = {
    "scienceqa.csv": "d6cd44b1000b5a07036fc84fe84ade3085c168f9064559e2bf41d9605212c2d9",
    "official-problems.json": "4d9b598da966d9736dd79e430a97da861a2216aeb7483a5092350e823ab20ce7",
    "official-splits.json": "85c7820b9f136e572579a01dab2c77a7f8140b59211e421fa5182491d45ee3a7",
}


def text_fingerprint(problem):
    return (
        problem["question"],
        tuple(problem["choices"]),
        str(problem["answer"]),
        problem.get("hint") or "",
    )


def matches_official(row, problem, index):
    try:
        return (
            row["question_id"] == str(index)
            and row["question_en"] == problem["question"]
            and (row["hint"] or "") == (problem.get("hint") or "")
            and ast.literal_eval(row["choices"]) == problem["choices"]
            and str(row["answer"]) == str(problem["answer"])
            and problem["split"] == "train"
            and bool(row["image"]) == bool(problem.get("image"))
        )
    except (ValueError, SyntaxError, KeyError):
        return False


def main():
    for name, expected in SHA256.items():
        if hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected hash for {name}")
    problems = json.loads((SOURCE / "official-problems.json").read_text(encoding="utf-8"))
    splits = json.loads((SOURCE / "official-splits.json").read_text(encoding="utf-8"))
    with (SOURCE / "scienceqa.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    train = splits["train"]
    holdout = splits["val"] + splits["test"]
    if (
        len(rows) != len(train)
        or len(set(train)) != len(train)
        or len(set(holdout)) != len(holdout)
        or set(train) & set(holdout)
    ):
        raise ValueError("Unexpected split sizes or overlapping original IDs")
    for index, (row, pid) in enumerate(zip(rows, train, strict=True)):
        problem = problems[pid]
        if not matches_official(row, problem, index):
            raise ValueError(f"Official train alignment failed at row {index}")
        if problem.get("image") and not row["image"].startswith("<PIL."):
            raise ValueError(f"Unexpected image representation at row {index}")
    holdout_questions = {problems[pid]["question"] for pid in holdout}
    holdout_fingerprints = {text_fingerprint(problems[pid]) for pid in holdout}
    counts = Counter()
    with OUTPUT.open("x", encoding="utf-8") as dst:
        for row, pid in zip(rows, train, strict=True):
            problem = problems[pid]
            has_image = bool(problem.get("image"))
            same_question = problem["question"] in holdout_questions
            same_fingerprint = text_fingerprint(problem) in holdout_fingerprints
            counts["aligned_train"] += 1
            counts["has_image"] += has_image
            counts["holdout_question_stem_shared"] += same_question
            counts["holdout_text_fingerprint_shared"] += same_fingerprint
            dst.write(
                json.dumps(
                    {
                        "source_id": row["question_id"],
                        "official_id": pid,
                        "original_split": "train",
                        "has_image": has_image,
                        "image_bytes_in_csv": False,
                        "holdout_question_stem_shared": same_question,
                        "holdout_text_fingerprint_shared": same_fingerprint,
                        "training_approved": False,
                    }
                )
                + "\n"
            )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
