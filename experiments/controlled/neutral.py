"""Hold 25 candidates fixed while toggling names and Hindi orthography."""

import csv
import json
import re
from pathlib import Path

import numpy as np
from experiments.controlled.benchmark import LANGS, POLICIES, STYLES, encode, generate

from hinglish_search.paths import PROXY_DIR
from hinglish_search.schema import Query, write_jsonl


def examples():
    with POLICIES.with_name("roman.psv").open(encoding="utf-8") as f:
        roman = dict(csv.reader(f, delimiter="|"))
    first = {}
    for fact in generate():
        first.setdefault(fact["intent"], fact)
    if first.keys() != roman.keys():
        raise ValueError("Incomplete transliteration table")
    for intent, fact in first.items():
        # A fixed number prevents answer values from identifying the intent.
        fact["answers"] = {k: re.sub(r"\d+", "5", v) for k, v in fact["answers"].items()}
        fact["answers"]["roman_doc"] = roman[intent].replace("#", "5")
        fact["value"] = 5
        yield fact


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=Path("results/controlled"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    facts = list(examples())
    languages = (*LANGS, "roman_doc")
    queries = []
    docs = []
    for named in [False, True]:
        for f in facts:
            prefix = f["brand"] + " " if named else ""
            queries.extend(prefix + f["questions"][s] for s in STYLES)
            docs.extend(prefix + f["answers"][lang] for lang in languages)
    write_jsonl(
        PROXY_DIR / "synthetic" / "neutral" / "queries.jsonl",
        [
            Query(query_id=f"n{i}", text=q, provenance="llm-pilot", split="test")
            for i, q in enumerate(queries[: len(queries) // 2])
        ],
    )
    for model in ["embeddinggemma-2", "eg2-hinglish-v1"]:
        q, d = encode(args.models / model, "fp32", queries, docs)
        scores = q.reshape(2, len(facts) * len(STYLES), -1) @ d.reshape(
            2, len(facts) * len(languages), -1
        ).transpose(0, 2, 1)
        scores = scores.reshape(2, len(facts), len(STYLES), len(facts), len(languages))
        np.save(args.output / f"{model}-neutral.npy", scores)
        print(model, STYLES)
        for named, table in zip(["anonymous", "named"], scores, strict=True):
            correct = table.argmax(axis=2) == np.arange(len(facts))[:, None, None]
            target = table[np.arange(len(facts)), :, np.arange(len(facts)), :]
            hi_preferred = target[:, :, 1] > target[:, :, 3]
            print(
                named,
                json.dumps(
                    {k: v.tolist() for k, v in zip(languages, correct.sum(axis=0).T, strict=True)}
                ),
                "Devanagari beats Roman Hindi for same fact",
                hi_preferred.sum(axis=0).tolist(),
            )


if __name__ == "__main__":
    main()
