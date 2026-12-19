"""Build a conservative medical review pool; never approve examples for training."""

import csv
import io
import json
import re
import tarfile
import zipfile
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from experiments.pilot.clean_collection import PLACEHOLDER, PRIVATE
from experiments.pilot.match_and_screen import index_questions, similar

from hinglish_search.gen.clean import load_protected_texts
from hinglish_search.text import tokenize

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "data/train/code-clean-v2"


def url_key(url):
    parts = urlsplit(url.strip().lower())
    return (parts.netloc.removeprefix("www."), parts.path.rstrip("/"))


def shingles(text, size=7):
    tokens = tokenize(text)
    return {" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def first_sentences(text, limit=1000):
    """Take complete leading sentences, never label later chunks as answers."""
    sentences = re.split(r"(?<=[.!?।])\s+", text.strip())
    result = ""
    for sentence in sentences:
        if len(sentence) > limit:
            break
        candidate = (result + " " + sentence).strip()
        if len(candidate) > limit:
            break
        result = candidate
    return result


def source_test_answers():
    path = ROOT / "data/external/candidates/medquad/source.tar.gz"
    with tarfile.open(path, "r:gz") as archive:
        item = next(m for m in archive if m.name.endswith("2479-Answers.zip"))
        with zipfile.ZipFile(io.BytesIO(archive.extractfile(item).read())) as z:
            name = next(n for n in z.namelist() if n.endswith(".csv") and "__MACOSX" not in n)
            with io.TextIOWrapper(z.open(name), encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
    urls, grams, questions = set(), set(), []
    for row in rows:
        content = row["Answer"]
        match = re.search(r"(?m)^URL:\s*(\S+)", content)
        if match:
            urls.add(url_key(match.group(1)))
        match = re.search(r"(?m)^Question:\s*(.+)", content)
        if match:
            questions.append(match.group(1))
        match = re.search(r"(?s)\bAnswer:\s*(.*)", content)
        if match:
            grams.update(shingles(match.group(1)))
    return urls, grams, questions


def main():
    protected = load_protected_texts(public_benchmarks=True)
    questions = [q for values in protected.values() for q in values]
    urls, grams, test_questions = source_test_answers()
    questions.extend(test_questions)
    sets, index = index_questions(questions)
    if len(urls) < 100 or len(sets) < 1000:
        raise ValueError("Incomplete benchmark protection")
    counts = Counter()
    with (
        (FOLDER / "refined-candidates.jsonl").open(encoding="utf-8") as src,
        (FOLDER / "medical-review-pool.jsonl").open("x", encoding="utf-8") as dst,
    ):
        for line in src:
            row = json.loads(line)
            if row["source"] != "medquad":
                continue
            counts["input"] += 1
            q, text, meta = row["question"], row["text"], row["metadata"]
            if (
                PRIVATE.search(q)
                or PRIVATE.search(text)
                or PLACEHOLDER.search(q)
                or PLACEHOLDER.search(text)
            ):
                counts["privacy_or_placeholder"] += 1
            elif url_key(meta.get("source_url") or "") in urls:
                counts["benchmark_source_page"] += 1
            elif similar(q, sets, index):
                counts["benchmark_question_overlap"] += 1
            elif len(shingles(text) & grams) >= 3:
                counts["benchmark_passage_overlap"] += 1
            else:
                passage = first_sentences(text)
                if len(passage) < 60:
                    counts["no_complete_passage"] += 1
                    continue
                result = {
                    "source": "medquad",
                    "source_id": row["source_id"],
                    "source_url": meta.get("source_url"),
                    "question": q,
                    "passage": passage,
                    "status": "needs_manual_and_medical_review",
                }
                dst.write(json.dumps(result, ensure_ascii=False) + "\n")
                counts["review_pool"] += 1
    (FOLDER / "medical-summary.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
