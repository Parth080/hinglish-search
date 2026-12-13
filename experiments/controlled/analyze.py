"""Compare frozen runs from benchmark.py on the same matched facts."""

import argparse
import json
from pathlib import Path

import numpy as np
from experiments.controlled.benchmark import LANGS, STYLES

from hinglish_search.paths import RESULTS
from hinglish_search.serve.encoder import sha256_of


def ranks(scores):
    """Stable rank of the matching fact. Resolve ties by original document order."""
    if scores.ndim != 3 or scores.shape[0] != scores.shape[2] or not np.isfinite(scores).all():
        raise ValueError("Expected a finite fact x style x fact matrix")
    order = np.argsort(-scores, axis=2, kind="stable")
    target = np.arange(len(scores))[:, None, None]
    return (order == target).argmax(axis=2) + 1, order[:, :, 0]


def share(wins):
    return {name: float((wins == idx).mean()) for idx, name in enumerate(LANGS)}


def describe(scores, facts):
    if scores.shape != (len(facts), len(STYLES), len(facts), len(LANGS)):
        raise ValueError("Scores and facts disagree")
    brands = np.array([f["brand"] for f in facts])
    ids = np.arange(len(facts))[:, None]
    styles = np.arange(len(STYLES))[None, :]
    tables = {}
    for k, index in enumerate((*LANGS, "combined")):
        combined = index == "combined"
        matrix = scores.max(axis=3) if combined else scores[:, :, :, k]
        rank, first = ranks(matrix)
        correct = rank == 1
        mrr = np.where(rank <= 10, 1 / rank, 0)
        wrong_brand = brands[first] != brands[:, None]
        if combined:
            winner = scores[ids, styles, first].argmax(axis=2)
            same = brands[:, None, None] == brands[None, None, :]
            filtered = np.where(same, matrix, -np.inf).argmax(axis=2)
        table = {}
        for j, style in enumerate(STYLES):
            table[style] = {
                "top1": float(correct[:, j].mean()),
                "mrr10": float(mrr[:, j].mean()),
                "wrong_brand": int(wrong_brand[:, j].sum()),
                "wrong_intent_same_brand": int((~wrong_brand[:, j] & ~correct[:, j]).sum()),
            }
            if combined:
                table[style]["known_brand_top1"] = float((filtered[:, j] == ids[:, 0]).mean())
                table[style]["first_language"] = share(winner[:, j])
        tables[index] = table
    return tables


def paired_interval(delta, labels):
    """Resample intent patterns together, each represented by 20 brands."""
    keys, ids = np.unique(labels, return_inverse=True)
    sizes = np.bincount(ids)
    totals = np.bincount(ids, weights=delta)
    sample = np.random.default_rng(13).integers(len(keys), size=(10000, len(keys)))
    draws = totals[sample].sum(axis=1) / sizes[sample].sum(axis=1)
    return {"delta": float(np.mean(delta)), "interval": np.percentile(draws, [2.5, 97.5]).tolist()}


def compare(base, tuned, facts):
    """Paired changes in top-1 across three separate document indexes."""
    changes = []
    for k in range(len(LANGS)):
        a, _ = ranks(base[:, :, :, k])
        b, _ = ranks(tuned[:, :, :, k])
        changes.append((b == 1).astype(float) - (a == 1))
    delta = np.mean(changes, axis=0)
    result = {s: delta[:, j] for j, s in enumerate(STYLES)}
    result["mixed_vs_en"] = result["mixed"] - result["en"]
    result["typo_vs_mixed"] = result["typo"] - result["mixed"]
    result["roman_vs_hi"] = result["roman"] - result["hi"]
    return {
        name: paired_interval(values, [f["intent"] for f in facts])
        for name, values in result.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "controlled")
    parser.add_argument("--mode", choices=("int8", "fp32"), required=True)
    args = parser.parse_args()
    path = args.output / "facts.jsonl"
    facts = [json.loads(s) for s in path.read_text().splitlines()]
    arrays = []
    report = {}
    for name in ["embeddinggemma-2", "eg2-hinglish-v1"]:
        with np.load(args.output / f"{name}-{args.mode}.npz") as data:
            if str(data["version"]) != sha256_of(path):
                raise ValueError("Mismatched dataset fingerprint")
            scores = data["scores"]
            arrays.append(scores)
            report[name] = describe(scores, facts)
            print(name, args.mode, *STYLES)
            for index, table in report[name].items():
                print(index, *[round(row["top1"] * 100, 2) for row in table.values()])
            print(
                "First document language for mixed queries",
                report[name]["combined"]["mixed"]["first_language"],
            )
    report["paired"] = compare(*arrays, facts)
    a, b = (x.max(axis=3).argmax(axis=2) == np.arange(len(facts))[:, None] for x in arrays)
    report["combined_changes"] = {
        style: {
            "fixed": int((~a[:, j] & b[:, j]).sum()),
            "lost": int((a[:, j] & ~b[:, j]).sum()),
            **paired_interval(b[:, j].astype(float) - a[:, j], [f["intent"] for f in facts]),
        }
        for j, style in enumerate(STYLES)
    }
    print(json.dumps(report["paired"]))
    (args.output / f"summary-{args.mode}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
