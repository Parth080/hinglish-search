"""Check locally recorded source holds without loading model dependencies."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"


def held_source_ids(rows, folder=ROOT):
    held_ids, held_medical_pages = set(), set()
    for filename in (
        "general-source-hold.jsonl",
        "medical-source-hold.jsonl",
        "scienceqa-translation-hold.jsonl",
    ):
        path = folder / filename
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as src:
            for line in src:
                source_id = json.loads(line)["source_id"]
                held_ids.add(source_id)
                if filename.startswith("medical-"):
                    held_medical_pages.add(source_id.split("#", 1)[0])
    return [
        row["source_id"]
        for row in rows
        if row["source_id"] in held_ids or row["source_id"].split("#", 1)[0] in held_medical_pages
    ]
