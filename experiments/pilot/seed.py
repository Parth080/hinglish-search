"""Build a small diagnostic training shard, with no downloads or model calls."""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from experiments.pilot.reserve import snapshot

from hinglish_search.eval.public import load_task
from hinglish_search.gen.clean import load_protected_texts
from hinglish_search.hygiene import find_leaks
from hinglish_search.paths import EXTERNAL_DIR, PROXY_DIR, TRAIN_DIR
from hinglish_search.schema import Doc, Query, doc_to_text, read_jsonl, write_jsonl
from hinglish_search.serve.encoder import sha256_of
from hinglish_search.text import normalize
from hinglish_search.train.prepare import TrainRow, check_rows

HERE = Path(__file__).parent
STYLES = ("mixed", "chat", "roman", "en", "hi")
PREFIXES = ("Zel", "Ruv", "Yom", "Hep", "Tiv", "Nol", "Kav", "Pim", "Wor", "Dax")
SUFFIXES = ("avi", "avo", "uvi", "uvo")


def examples():
    with (HERE / "intents.psv").open(encoding="utf-8") as f:
        items = list(csv.DictReader(f, delimiter="|"))
    domains = list(dict.fromkeys(x["domain"] for x in items))
    rng = random.Random(51)
    docs = {}
    pairs = []
    for prefix, domain in zip(PREFIXES, domains, strict=True):
        intents = [x for x in items if x["domain"] == domain]
        if len(intents) != 4:
            raise ValueError("Expected two pairs of related intents per domain")
        for i, item in enumerate(intents):
            for j, value in enumerate(rng.sample(range(3, 25), 4)):
                brand = prefix + SUFFIXES[j]
                key = (domain, i, j)
                uid = f"seed-{brand}-{item['intent']}"
                docs[key] = Doc(
                    doc_id=uid,
                    group_id=uid,
                    source_id="synthetic-v2-seed",
                    domain=domain,
                    lang="en",
                    title=brand,
                    text=item["answer"].replace("#", str(value)),
                    url=f"urn:synthetic:{uid}",
                    split="train",
                )
                for k, style in enumerate(STYLES):
                    anchor = (
                        brand + " " + item[style] if (i + j + k) % 2 else item[style] + " " + brand
                    )
                    wrong = (domain, i, j ^ 1) if (i + k) % 2 else (domain, i ^ 1, j)
                    pairs.append((anchor, item[style], key, wrong, style))
    return docs, pairs


def prepare(docs, pairs, protected, passages):
    forms = list(dict.fromkeys(x for p in pairs for x in p[:2]))
    if len({normalize(p[0]) for p in pairs}) != len(pairs):
        raise ValueError("Duplicate anchor")
    blocked = set()
    # Bound intermediate sparse products. TF-IDF weights are local to each block.
    for start in range(0, len(protected), 1000):
        leaks = find_leaks(forms, protected[start : start + 1000])
        blocked.update(forms[l.train_index] for l in leaks)
    corpus = {normalize(text) for text in passages}
    if any(normalize(x) in corpus for d in docs.values() for x in [d.text, doc_to_text(d)]):
        raise ValueError("Evaluation passage in seed")
    rows = []
    counts = Counter()
    for anchor, plain, key, wrong, style in pairs:
        if anchor in blocked or plain in blocked:
            continue
        d, n = docs[key], docs[wrong]
        kind = "entity" if key[1] == wrong[1] else "intent"
        counts[kind] += 1
        counts[style] += 1
        counts[d.domain] += 1
        rows.append(
            TrainRow(
                anchor=anchor,
                positive=doc_to_text(d),
                doc_id=d.doc_id,
                group_id=d.group_id,
                negatives=[doc_to_text(n)],
                negative_doc_ids=[n.doc_id],
                negative_group_ids=[n.group_id],
            )
        )
    if not rows:
        raise ValueError("No examples survived screening")
    check_rows(rows, list(docs.values()))
    random.Random(13).shuffle(rows)
    return rows, dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proxy", type=Path, default=PROXY_DIR, help="Hinglish-TOP and Patle root")
    parser.add_argument("--output", type=Path, default=TRAIN_DIR / "v2-seed")
    args = parser.parse_args()
    if snapshot(args.proxy) != json.loads((HERE / "holdout.json").read_text()):
        raise ValueError("Holdout fingerprints changed")
    protected = load_protected_texts(public_benchmarks=True)
    texts = protected["testset"] + protected["proxy"]
    passages = []
    for path in sorted(args.proxy.glob("*/queries.jsonl")):
        texts.extend(q.text for q in read_jsonl(path, Query))
        passages.extend(d.text for d in read_jsonl(path.with_name("docs.jsonl"), Doc))
    for name in ("bharat", "hinglish"):
        task = load_task(name, EXTERNAL_DIR / "benchmarks" / name)
        texts.extend(task.queries.values())
        passages.extend(task.docs.values())
    texts = sorted(set(texts))
    docs, pairs = examples()
    rows, counts = prepare(docs, pairs, texts, passages)
    out = args.output
    write_jsonl(out / "docs.jsonl", docs.values())
    write_jsonl(out / "rows.jsonl", rows)
    report = {
        "source": "synthetic templates",
        "candidate_rows": len(pairs),
        "kept": len(rows),
        "counts": counts,
        "distinct_protected": len(texts),
        "distinct_passages": len(set(passages)),
        "files": {f: sha256_of(out / f) for f in ("docs.jsonl", "rows.jsonl")},
    }
    (out / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
