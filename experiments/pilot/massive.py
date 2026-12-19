"""Collect aligned English/Hindi MASSIVE train examples for later review."""

import hashlib
import json
import tarfile
from collections import Counter
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[2] / "data/external/candidates/massive"
    archive = root / "massive-1.1.tar.gz"
    with archive.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    languages = {}
    with tarfile.open(archive, "r:gz") as source:
        for item in source:
            locale = Path(item.name).stem
            if locale not in {"en-US", "hi-IN"} or not item.isfile():
                continue
            if locale in languages:
                raise ValueError(f"Duplicate locale: {locale}")
            rows = {}
            for line in source.extractfile(item):
                row = json.loads(line)
                if row["partition"] != "train":
                    continue
                if row["locale"] != locale or row["id"] in rows:
                    raise ValueError(f"Invalid locale or duplicate id in {locale}")
                rows[row["id"]] = row
            languages[locale] = rows
    if set(languages) != {"en-US", "hi-IN"}:
        raise ValueError("Missing locale")
    english, hindi = languages["en-US"], languages["hi-IN"]
    if english.keys() != hindi.keys():
        raise ValueError("Train IDs do not align")
    pairs = []
    for key in sorted(english):
        en, hi = english[key], hindi[key]
        if en["intent"] != hi["intent"] or en["scenario"] != hi["scenario"]:
            raise ValueError(f"Label mismatch for {key}")
        pairs.append(
            {
                "id": key,
                "scenario": en["scenario"],
                "intent": en["intent"],
                "english": en["utt"],
                "hindi": hi["utt"],
                "status": "pending_review",
            }
        )
    output = root / "aligned-train-candidates.jsonl"
    with output.open("x", encoding="utf-8") as stream:
        for pair in pairs:
            stream.write(json.dumps(pair, ensure_ascii=False) + "\n")
    print("Archive SHA-256:", digest)
    print("Aligned candidates:", len(pairs))
    print("Scenarios:", dict(sorted(Counter(p["scenario"] for p in pairs).items())))
    print("Candidates need quality and benchmark-overlap checks before training.")


if __name__ == "__main__":
    main()
