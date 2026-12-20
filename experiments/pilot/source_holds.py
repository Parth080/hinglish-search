"""Check locally recorded source holds without loading model dependencies."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"


def held_source_ids(rows, folder=ROOT):
    held_ids, held_medical_pages = set(), set()
    quality_holds = set()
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
    for filename in ("source-quality-flags-v1.jsonl", "quality-sample-holds-v1.jsonl",
                     "quality-sample-holds-v2.jsonl", "full-number-holds-v1.jsonl",
                     "model-review-holds-v1.jsonl", "qa-model-holds-v1.jsonl"):
        quality_file = folder / filename
        if quality_file.exists():
            with quality_file.open(encoding="utf-8") as src:
                for line in src:
                    record = json.loads(line)
                    quality_holds.add((record["source"], record["source_id"]))
    quality_ids = {source_id for _, source_id in quality_holds}
    return [
        row["source_id"]
        for row in rows
        if row["source_id"] in held_ids or row["source_id"].split("#", 1)[0] in held_medical_pages
        or (row.get("source"), row["source_id"]) in quality_holds
        or (not row.get("source") and row["source_id"] in quality_ids)
    ]
