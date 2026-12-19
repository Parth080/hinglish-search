"""Identify answer-containing passages and screen reordered benchmark questions."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from hinglish_search.gen.clean import load_protected_texts
from hinglish_search.text import phonetic_tokens

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "data/train/code-clean-v2"


def match_passage(text, spans, limit=1400):
    """Return a bounded slice containing an explicit source answer, if found."""
    for span in spans:
        if not isinstance(span, str):
            continue
        span = " ".join(span.split())
        if not span or len(span) > limit:
            continue
        offset = text.find(span)
        if offset < 0:
            continue
        start = max(0, offset - (limit - len(span)) // 2)
        end = min(len(text), start + limit)
        start = max(0, end - limit)
        return text[start:end]
    return None


def token_set(text):
    return frozenset(phonetic_tokens(text))


def index_questions(questions):
    sets, index = [], defaultdict(list)
    for question in questions:
        tokens = token_set(question)
        if len(tokens) < 3:
            continue
        idx = len(sets)
        sets.append(tokens)
        for token in tokens:
            index[token].append(idx)
    return sets, index


def similar(question, sets, index, threshold=0.8):
    tokens = token_set(question)
    if len(tokens) < 3:
        return False
    # A Jaccard >= threshold requires this many shared query tokens.
    needed = math.ceil(threshold * len(tokens))
    anchors = sorted(tokens, key=lambda t: len(index.get(t, ())))[: len(tokens) - needed + 1]
    candidates = set()
    for token in anchors:
        candidates.update(index.get(token, ()))
    return any(
        len(tokens & sets[i]) / len(tokens | sets[i]) >= threshold for i in candidates
    )


def main():
    protected = load_protected_texts(public_benchmarks=True)
    questions = [text for values in protected.values() for text in values]
    for base in (ROOT / "data/proxy", ROOT.parent / "data/proxy"):
        for path in base.rglob("queries.jsonl"):
            with path.open(encoding="utf-8") as stream:
                questions.extend(json.loads(line).get("text", "") for line in stream)
    sets, index = index_questions(questions)
    if len(sets) < 1000:
        raise ValueError("Incomplete benchmark registry")
    stats = Counter()
    with (FOLDER / "phonetic-screened.jsonl").open(encoding="utf-8") as src, (
        FOLDER / "review-candidates.jsonl"
    ).open("x", encoding="utf-8") as dst:
        for line in src:
            row = json.loads(line)
            if similar(row["question"], sets, index):
                stats["question_overlap_excluded"] += 1
                continue
            if row["kind"] == "context_qa":
                passage = match_passage(row["text"], row["metadata"].get("answer_spans", []))
                if passage:
                    row["answer_containing_passage"] = passage
                    stats["span_found"] += 1
                else:
                    stats["span_not_found"] += 1
            stats["remaining"] += 1
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
    (FOLDER / "match-summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
