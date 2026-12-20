"""Screen existing Hinglish pairs; outputs are candidates, not approved training data."""

import ast
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import psutil
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from experiments.pilot.clean_collection import PLACEHOLDER, PRIVATE
from experiments.pilot.match_and_screen import index_questions, similar
from experiments.pilot.medical_pilot_run import memory_free_percent
from experiments.pilot.scienceqa_verify import SHA256 as SCIENCE_HASHES
from hinglish_search.gen.clean import load_protected_texts
from hinglish_search.text import has_devanagari, normalize, phonetic_tokens

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "data/external/candidates"
OUTPUT = ROOT / "data/train/code-clean-v2/existing-hinglish"
REVISIONS = {
    "hinglish-retrieval-train": "22c7bab4d118ac00317d51e26da0429b375af165",
    "hinge": "e25a10382d9adb77f3a4f03b721fbd0a43c0de4c",
}
SOURCE_HASHES = {
    "hinglish-retrieval-train/data/train.jsonl": "46d1ae7f06a33bffaa72b50c2d8eb1f3b179435c54c3bf6877aa3ff724670b66",
    "hinge/HinGE.csv": "dcfaf37ca9d7528e27da7be6b0cfffafb8bbe7825fe4da45077b96236cd9c9c3",
    **{
        f"scienceqa_hindi/{name}": SCIENCE_HASHES[name]
        for name in ("official-splits.json", "official-problems.json")
    },
}
FORMAT_PLACEHOLDER = re.compile(r"\{[^{}\n]{1,80}\}|%(?:\d+\$)?[sdif](?![a-z])", re.I)


def pair_key(query, passage):
    return hashlib.sha256((normalize(query) + "\0" + normalize(passage)).encode()).digest()


def valid_text(value):
    return (
        isinstance(value, str)
        and bool(value.strip())
        and len(value) <= 5000
        and not PRIVATE.search(value)
        and not PLACEHOLDER.search(value)
        and not FORMAT_PLACEHOLDER.search(value)
    )


def phonetic(value):
    tokens = phonetic_tokens(value)
    return "".join(tokens) if len(tokens) >= 3 else ""


def possible_alignment_error(variants, english):
    """Flag obvious disagreements; this does not establish semantic equivalence."""
    english_words = set(re.findall(r"[a-z]+", english.lower()))
    english_numbers = set(re.findall(r"\d+", english))
    for variant in variants:
        words = re.findall(r"[a-z]+", variant.lower())
        content = {word for word in words if word not in ENGLISH_STOP_WORDS and len(word) > 2}
        if (
            len(words) >= 5
            and sum(word in ENGLISH_STOP_WORDS for word in words) >= 2
            and len(content) >= 3
            and not content.intersection(english_words)
        ):
            return True
        if set(re.findall(r"\d+", variant)) - english_numbers:
            return True
    return False


def protected_data():
    questions = [
        x for group in load_protected_texts(public_benchmarks=True).values() for x in group if x
    ]
    docs = set()
    for base in (ROOT / "data/proxy", ROOT.parent / "data/proxy"):
        for path in base.rglob("queries.jsonl"):
            with path.open(encoding="utf-8") as stream:
                questions.extend(json.loads(line).get("text", "") for line in stream)
        for path in base.rglob("docs.jsonl"):
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    docs.update(normalize(row[k]) for k in ("text", "title") if row.get(k))
    with (ROOT / "data/external/benchmarks/hinglish/corpus.jsonl").open() as stream:
        docs.update(normalize(json.loads(line)["text"]) for line in stream)
    with (ROOT / "data/external/benchmarks/bharat/data/indic_cross_script.jsonl").open() as stream:
        docs.update(normalize(json.loads(line)["passage"]) for line in stream)
    science = SOURCES / "scienceqa_hindi"
    problems = json.loads((science / "official-problems.json").read_text(encoding="utf-8"))
    splits = json.loads((science / "official-splits.json").read_text(encoding="utf-8"))
    held = splits["val"] + splits["test"]
    if not held or set(held) & set(splits["train"]):
        raise ValueError("ScienceQA holdout registry incomplete")
    for pid in held:
        record = problems[pid]
        if record.get("question"):
            questions.append(record["question"])
        docs.update(
            normalize(record[k])
            for k in ("hint", "solution", "lecture")
            if isinstance(record.get(k), str) and record[k].strip()
        )
    exact = {normalize(x) for x in questions if x}
    sounds = {phonetic(x) for x in questions if x}
    sounds.discard("")
    if len(exact) < 1000 or len(docs) < 1000:
        raise ValueError("Benchmark registry incomplete")
    sets, index = index_questions(questions)
    return exact, sounds, docs, sets, index


def overlaps(queries, passages, protected):
    exact, sounds, docs, sets, index = protected
    return any(normalize(x) in docs or normalize(x) in exact for x in passages) or any(
        normalize(q) in exact or (phonetic(q) and phonetic(q) in sounds) or similar(q, sets, index)
        for q in queries
    )


def groups():
    path = SOURCES / "hinglish-retrieval-train/data/train.jsonl"
    with path.open(encoding="utf-8") as src:
        for n, line in enumerate(src, 1):
            row = json.loads(line)
            yield "hinglish-retrieval-train", str(n), row
    path = SOURCES / "hinge/HinGE.csv"
    with path.open(encoding="utf-8-sig", newline="") as src:
        for n, row in enumerate(csv.DictReader(src), 1):
            yield "hinge", str(n), row


def extract(source, row):
    if source == "hinglish-retrieval-train":
        queries = row.get("queries_hinglish")
        if not isinstance(queries, list) or len(queries) != 3:
            return None
        checks = queries + [row.get("query_english"), row.get("query_hindi")]
        passages = [row.get("passage"), row.get("hard_negative")]
        if not all(valid_text(x) for x in checks + passages):
            return None
        return checks, passages, [(q, passages[0]) for q in checks]
    english, hindi = row.get("English"), row.get("Hindi")
    raw = row.get("Human-generated Hinglish")
    if (
        not valid_text(english)
        or not valid_text(hindi)
        or not isinstance(raw, str)
        or len(raw) > 15000
    ):
        return None
    try:
        variants = ast.literal_eval(raw)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None
    if not isinstance(variants, list) or not variants or not all(valid_text(v) for v in variants):
        return None
    return (
        variants + [english, hindi],
        [english, hindi],
        [(v, english) for v in variants if not has_devanagari(v)],
    )


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    if memory_free_percent() < 65 or psutil.cpu_percent(interval=1) > 60:
        raise RuntimeError("Machine is too busy to begin")
    for filename, expected in SOURCE_HASHES.items():
        with (SOURCES / filename).open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected source hash: {filename}")
    protected = protected_data()
    old, old_primary = set(), set()
    with (ROOT / "data/train/code-clean-v2/refined-candidates.jsonl").open(
        encoding="utf-8"
    ) as stream:
        for line in stream:
            row = json.loads(line)
            q = row.get("question")
            if q:
                for value in (row.get("text"), row.get("answer_containing_passage")):
                    if value:
                        old.add(pair_key(q, value))
                primary = (
                    row.get("answer_containing_passage")
                    if row.get("kind") == "context_qa"
                    else row.get("text")
                    if row.get("kind") in {"qa", "translation"}
                    else None
                )
                if primary:
                    old_primary.add(pair_key(q, primary))
    stats, candidates = Counter(), []
    for row_number, (source, source_id, row) in enumerate(groups(), 1):
        if row_number % 250 == 0 and (memory_free_percent() < 50 or psutil.cpu_percent() > 80):
            raise RuntimeError("Machine is too busy to continue")
        stats[f"{source}_source_rows"] += 1
        extracted = extract(source, row)
        if extracted is None:
            stats[f"{source}_invalid_or_private_rows"] += 1
            continue
        checks, passages, pairs = extracted
        if overlaps(checks, passages, protected):
            stats[f"{source}_benchmark_flagged_rows"] += 1
            continue
        if source == "hinge" and possible_alignment_error([q for q, _ in pairs], passages[0]):
            stats["hinge_alignment_flagged_rows"] += 1
            continue
        for query, passage in pairs:
            candidates.append((source, source_id, query.strip(), passage.strip()))
    if stats["hinglish-retrieval-train_source_rows"] != 17048 or stats["hinge_source_rows"] != 1976:
        raise ValueError("Unexpected number of source rows")
    passages_by_query = defaultdict(set)
    for _, _, q, doc in candidates:
        passages_by_query[normalize(q)].add(hashlib.sha256(normalize(doc).encode()).digest())
    seen = set(old)
    OUTPUT.mkdir(parents=True)
    with (OUTPUT / "pairs.jsonl").open("x", encoding="utf-8") as dst:
        for source, source_id, query, doc in candidates:
            if len(passages_by_query[normalize(query)]) > 1:
                stats[f"{source}_ambiguous_query_pairs"] += 1
                continue
            key = pair_key(query, doc)
            if key in seen:
                stats[f"{source}_duplicate_pairs"] += 1
                continue
            seen.add(key)
            stats[f"{source}_candidate_pairs"] += 1
            dst.write(
                json.dumps(
                    {
                        "source": source,
                        "source_revision": REVISIONS[source],
                        "source_id": source_id,
                        "query": query,
                        "positive": doc,
                        "kind": "retrieval"
                        if source == "hinglish-retrieval-train"
                        else "translation",
                        "training_approved": False,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    stats["total_candidate_pairs"] = sum(stats[f"{source}_candidate_pairs"] for source in REVISIONS)
    stats["previous_distinct_candidate_pairs"] = len(old_primary)
    stats["combined_distinct_candidate_pairs"] = len(old_primary) + stats["total_candidate_pairs"]
    stats["status"] = "requires_independent_quality_review"
    stats["note"] = (
        "Approximate overlap and privacy checks can miss issues; synthetic facts are unverified."
    )
    (OUTPUT / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
