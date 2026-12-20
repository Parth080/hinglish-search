"""Flag possible source problems. A clear flag list does not certify correctness."""

import json
import re
import tarfile
from collections import Counter
from pathlib import Path

import psutil

from experiments.pilot.medical_pilot_run import memory_free_percent

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "data/train/code-clean-v2"
ARCHIVE = ROOT / "data/external/candidates/massive/massive-1.1.tar.gz"
OUTPUT = FOLDER / "source-quality-flags-v1.jsonl"
IMAGE_REFERENCE = re.compile(
    r"\b(?:shown|seen|depicted|illustrated|displayed|given|provided|in|on|from)\s+(?:in\s+)?(?:the\s+|an?\s+)?(?:image|picture|figure|diagram|photograph|x[- ]?ray|radiograph|scan)\b"
    r"|\b(?:image|picture|figure|diagram|photograph|x[- ]?ray|radiograph|scan)\s+(?:above|below|shown|provided|depicts|shows)\b"
    r"|(?:चित्र|तस्वीर|आकृति|आरेख)\s*(?:में|देखें|दिखाए)", re.I
)


def needs_image(question):
    return bool(IMAGE_REFERENCE.search(question))


def localized_ids(archive):
    found = None
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith("/hi-IN.jsonl"):
                continue
            if found is not None:
                raise ValueError("Duplicate Hindi locale")
            found = set()
            for raw in tar.extractfile(member):
                row = json.loads(raw)
                if row.get("partition") == "train" and any(
                    item.get("method") == "localization" for item in row.get("slot_method", [])
                ):
                    found.add(str(row["id"]))
    if found is None:
        raise ValueError("Missing Hindi locale")
    return found


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    if memory_free_percent() < 65 or psutil.cpu_percent(interval=1) > 60:
        raise RuntimeError("Machine is too busy to start")
    localized = localized_ids(ARCHIVE)
    counts = Counter()
    with (FOLDER / "refined-candidates.jsonl").open(encoding="utf-8") as source, OUTPUT.open("x", encoding="utf-8") as out:
        for n, line in enumerate(source, 1):
            if n % 2000 == 0 and (memory_free_percent() < 50 or psutil.cpu_percent() > 80):
                raise RuntimeError("Resource limit reached; partial output must be discarded")
            row = json.loads(line)
            flags = []
            if row.get("source") == "massive_train" and row.get("source_id") in localized:
                flags.append("localized_slot_may_change_meaning")
            if needs_image(row.get("question") or ""):
                flags.append("question_may_require_missing_image")
            if flags:
                counts.update(flags)
                out.write(json.dumps({"source": row["source"], "source_id": row["source_id"],
                                      "flags": flags, "training_approved": False}) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
