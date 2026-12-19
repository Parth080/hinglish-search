"""Select 200 diverse candidates; every row remains pending review."""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"
OUTPUT = ROOT / "small-pilot-review.jsonl"


def rank(row):
    return hashlib.sha256((row["source"] + "\0" + row["source_id"]).encode()).digest()


def main():
    excluded = set()
    for name in (
        "general-eval-70.json",
        "medical-eval-70.json",
        "medical-eval-28.json",
        "general-squad-eight.json",
        "general-squad-fresh.json",
        "general-squad-literal-holdout.json",
        "medical-pilot-input.json",
        "medical-pilot-diverse.json",
        "medical-pilot-eight.json",
        "medical-pilot-fresh.json",
        "medical-pilot-child.json",
        "medical-eval-varied-input.json",
    ):
        excluded.update(r["source_id"] for r in json.loads((ROOT / name).read_text()))
    excluded_medical_pages = {
        value.split("#", 1)[0] for value in excluded if value.startswith("MedQuAD-")
    }
    titles = {}
    with (ROOT / "refined-candidates.jsonl").open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            if row["source"] == "squad_train":
                titles[row["source_id"]] = (row.get("metadata") or {}).get("title", "")
    excluded_titles = {titles[value] for value in excluded if value in titles}
    groups = {"medical": [], "general": [], "banking": [], "support": []}
    with (ROOT / "medical-template-review-v2.jsonl").open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            if row["source_id"].split("#", 1)[0] not in excluded_medical_pages:
                groups["medical"].append(row)
    with (ROOT / "sentence-passage-review-v2.jsonl").open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            if (
                row["source"] == "squad_train"
                and row["passage"]
                and row["source_id"] not in excluded
                and titles.get(row["source_id"]) not in excluded_titles
            ):
                row["title"] = titles.get(row["source_id"])
                groups["general"].append(row)
    with (ROOT / "support-review-pool-v3.jsonl").open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            if not row["quality_flags"]:
                groups["banking" if row["source"] == "bitext_banking" else "support"].append(row)
    selected = []
    for group, rows in groups.items():
        seen, intents = set(), Counter()
        for row in sorted(rows, key=rank):
            passage = row.get("passage") or row.get("text", "")
            # Prevent identical passages and cap each banking/support intent.
            identity = (
                row.get("source_url")
                or row.get("title")
                or hashlib.sha256(passage.encode()).hexdigest()
            )
            intent = (row.get("metadata") or {}).get("intent", "")
            if identity in seen or (intent and intents[intent] >= 3):
                continue
            seen.add(identity)
            intents[intent] += 1
            selected.append(
                {
                    "domain": group,
                    "source": row["source"],
                    "source_id": row["source_id"],
                    "source_url": row.get("source_url"),
                    "intent": intent,
                    "question": row["question"],
                    "passage": passage,
                    "answer_spans": row.get("answer_spans", []),
                    "hinglish": row.get("hinglish"),
                    "review_status": "pending",
                    "review_notes": "",
                    "training_approved": False,
                }
            )
            if sum(item["domain"] == group for item in selected) == 50:
                break
        if sum(item["domain"] == group for item in selected) != 50:
            raise ValueError(f"Insufficient diverse candidates for {group}")
    with OUTPUT.open("x", encoding="utf-8") as dst:
        for row in selected:
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(Counter(row["domain"] for row in selected)))


if __name__ == "__main__":
    main()
