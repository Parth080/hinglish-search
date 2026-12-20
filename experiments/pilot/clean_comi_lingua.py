"""Screen COMI-LINGUA MT train while reserving its full official test split."""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import psutil

from experiments.pilot.clean_existing_hinglish import (
    overlaps,
    pair_key,
    phonetic,
    protected_data,
    valid_text,
)
from experiments.pilot.match_and_screen import index_questions
from experiments.pilot.medical_pilot_run import memory_free_percent
from experiments.pilot.medical_risk_screen import flags as medical_flags
from hinglish_search.text import has_devanagari, normalize

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/external/candidates/comi-lingua"
PREVIOUS = ROOT / "data/train/code-clean-v2"
OUTPUT = PREVIOUS / "comi-lingua-screened"
REVISION = "7e42bf69a464a1a92d75133e5b99a92288fb5990"
HASHES = {
    "MT_train.csv": "9a9bf88ced2cd94925549cce0b3f361eb4ae1f70b1d4abf9fbeec22deae1a2cc",
    "MT_test.csv": "4160eb08b8db47fcc8925791c523746a73ea645b4b6c2f04f1fc0593f9e3c3e8",
}
EN_FIELDS = (
    "Annotator_1_en_translation",
    "Annotator_2_en_translation",
    "Annotator_3_en_translation",
)
ROMAN_FIELDS = (
    "Annotator_1_RH_translation",
    "annotator2_RH_translation",
    "annotator3_RH_translation",
)
MEDICAL_TERMS = re.compile(
    r"\b(?:medical|doctor|hospital|clinic|patient|disease|symptom|diagnos\w*|health|"
    r"healthcare|illness(?:es)?|vaccin\w*|immuni\w*|coronavirus|covid|doses?|"
    r"tele[- ]?consult\w*|bimari|beemari|ayushman|aiims|matritva|maternal|maternity|"
    r"surgery|cancer|diabetes|pregnan\w*|drug|treatment|medicine)\b",
    re.IGNORECASE,
)
CONTEXT_OR_ARTIFACT = re.compile(
    r"(?:\.{3}|…)"
    r"|\b(?:press_release|\d+(?:\.\d+)?\s*(?:kb|mb)|[\w.-]+\.pdf)\b"
    r"|^(?:this|that|these|those|he|she|they|it|in this|on this|is photo mein|is photo me|iske|uske|unke)\b"
    r"|\b(?:about|for|to|of|by|with|through|in|on)\s+(?:this|that|these|those|it)\b"
    r"|\b(?:seeing this|in such a situation|ise dekhte hue|haal hi mein)\b"
    r"|\b(?:today|yesterday|tomorrow|recently|currently|soon|latest|aaj|kal|abhi)\b",
    re.IGNORECASE,
)
SENSITIVE_CLAIM = re.compile(
    r"\b(?:accused|arrested|lawsuit|molest\w*|rape|sexual assault|criminal complaint|first information report)\b",
    re.IGNORECASE,
)


def possible_magnitude_change(roman, english):
    """Hold cross-unit translations for review, including potentially valid conversions."""
    return bool(
        re.search(r"\b(?:lakh|lakhs|lakhon)\b", roman, re.I)
        and re.search(r"\bmillions?\b", english, re.I)
        or re.search(r"\b(?:crore|crores|karod|karor)\b", roman, re.I)
        and re.search(r"\bbillions?\b", english, re.I)
    )


def majority(row, keys):
    values = [row.get(key, "").strip() for key in keys]
    if not all(valid_text(value) for value in values):
        return None
    counts = Counter(normalize(value) for value in values)
    best, count = counts.most_common(1)[0]
    return next(value for value in values if normalize(value) == best) if count >= 2 else None


def test_registry():
    texts, rows = set(), 0
    with (SOURCE / "MT_test.csv").open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            rows += 1
            texts.update(
                value.strip() for value in row.values() if isinstance(value, str) and value.strip()
            )
    if rows != 5000 or len(texts) < 10000:
        raise ValueError("Official test split is incomplete")
    exact = {normalize(value) for value in texts}
    sounds = {phonetic(value) for value in texts}
    sounds.discard("")
    sets, index = index_questions(texts)
    return exact, sounds, set(), sets, index


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    if memory_free_percent() < 65 or psutil.cpu_percent(interval=1) > 60:
        raise RuntimeError("Machine is too busy to start")
    for name, expected in HASHES.items():
        with (SOURCE / name).open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected source hash: {name}")
    hold_path = PREVIOUS / "comi-source-hold.jsonl"
    if not hold_path.exists():
        raise FileNotFoundError("Local source-hold file is required before screening")
    with hold_path.open(encoding="utf-8") as stream:
        held_source_ids = {json.loads(line)["source_id"] for line in stream if line.strip()}
    protected, heldout = protected_data(), test_registry()
    previous = set()
    with (PREVIOUS / "refined-candidates.jsonl").open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            q = row.get("question")
            if q:
                for value in (row.get("text"), row.get("answer_containing_passage")):
                    if value:
                        previous.add(pair_key(q, value))
    with (PREVIOUS / "existing-hinglish/pairs.jsonl").open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            previous.add(pair_key(row["query"], row["positive"]))

    counts, candidates = Counter(), []
    with (SOURCE / "MT_train.csv").open(encoding="utf-8-sig", newline="") as src:
        for n, row in enumerate(csv.DictReader(src), 1):
            if n % 250 == 0 and (memory_free_percent() < 50 or psutil.cpu_percent() > 80):
                raise RuntimeError("Machine is too busy to continue")
            counts["train_source_rows"] += 1
            if str(n) in held_source_ids:
                counts["locally_held_source_rows"] += 1
                continue
            fields = list(
                dict.fromkeys(
                    value.strip()
                    for value in row.values()
                    if isinstance(value, str) and value.strip()
                )
            )
            if not fields or any(not valid_text(value) for value in fields):
                counts["invalid_private_or_placeholder_rows"] += 1
                continue
            en, roman = majority(row, EN_FIELDS), majority(row, ROMAN_FIELDS)
            if not en or not roman:
                counts["no_exact_annotator_majority_rows"] += 1
                continue
            if (
                has_devanagari(roman)
                or not re.search(r"[a-z]", roman, re.IGNORECASE)
                or normalize(roman) == normalize(en)
            ):
                counts["not_distinct_roman_rows"] += 1
                continue
            if medical_flags(roman, en) or MEDICAL_TERMS.search(f"{roman} {en}"):
                counts["medical_context_held_rows"] += 1
                continue
            if CONTEXT_OR_ARTIFACT.search(en) or CONTEXT_OR_ARTIFACT.search(roman):
                counts["context_or_artifact_held_rows"] += 1
                continue
            if SENSITIVE_CLAIM.search(en):
                counts["sensitive_claim_held_rows"] += 1
                continue
            if possible_magnitude_change(roman, en):
                counts["magnitude_change_held_rows"] += 1
                continue
            if overlaps(fields, [], protected) or overlaps(fields, [], heldout):
                counts["benchmark_or_reserved_test_flagged_rows"] += 1
                continue
            candidates.append((str(n), roman, en))
    if counts["train_source_rows"] != 24692:
        raise ValueError("Unexpected training split row count")
    doc_by_query = defaultdict(set)
    for _, q, doc in candidates:
        doc_by_query[normalize(q)].add(hashlib.sha256(normalize(doc).encode()).digest())
    seen = set(previous)
    OUTPUT.mkdir(parents=True)
    with (OUTPUT / "pairs.jsonl").open("x", encoding="utf-8") as dst:
        for source_id, query, doc in candidates:
            if len(doc_by_query[normalize(query)]) > 1:
                counts["ambiguous_query_pairs"] += 1
                continue
            key = pair_key(query, doc)
            if key in seen:
                counts["duplicate_pairs"] += 1
                continue
            seen.add(key)
            counts["candidate_pairs"] += 1
            dst.write(
                json.dumps(
                    {
                        "source": "comi-lingua-mt-train",
                        "source_revision": REVISION,
                        "source_id": source_id,
                        "query": query,
                        "positive": doc,
                        "kind": "translation",
                        "training_approved": False,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    counts["status"] = "requires_independent_quality_review"
    counts["note"] = (
        "Consensus and overlap heuristics can miss errors; the official test split is reserved."
    )
    (OUTPUT / "summary.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
