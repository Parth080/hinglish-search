"""Reproduce the development comparison with two explicit ONNX export paths."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from hinglish_search.eval.querysets import QuerySet, load_query_set
from hinglish_search.eval.runner import run_spec
from hinglish_search.eval.specs import get_spec
from hinglish_search.paths import PROXY_DIR, RESULTS
from hinglish_search.serve.encoder import check_files, sha256_of

SETS = ("patle", "hinglish_top_low_overlap", "hinglish_top_respelled", "hinglish_top")


def clusters(task: QuerySet) -> dict[str, int]:
    """Join queries sharing any correct answer, including transitive links."""
    adjacent = defaultdict(set)
    groups = task.doc_groups
    for qid, judgments in task.judgments.items():
        for doc_id, grade in judgments.items():
            if grade > 0:
                query, answer = ("q", qid), ("a", groups[doc_id])
                adjacent[query].add(answer)
                adjacent[answer].add(query)

    labels = {}
    count = 0
    for q in task.queries:
        root = ("q", q.query_id)
        if root in labels:
            continue
        stack = [root]
        while stack:
            node = stack.pop()
            if node not in labels:
                labels[node] = count
                stack.extend(adjacent[node])
        count += 1
    return {q.query_id: labels["q", q.query_id] for q in task.queries}


def paired(task, base, tuned):
    """Query-weighted MRR difference with a paired answer-cluster bootstrap."""
    labels = clusters(task)
    if not labels or labels.keys() != base.keys() or labels.keys() != tuned.keys():
        raise ValueError("Both runs must cover exactly the same nonempty query set")
    sizes = np.bincount(list(labels.values()))
    gains = [tuned[q]["mrr"] - base[q]["mrr"] for q in labels]
    sums = np.bincount(list(labels.values()), weights=gains)
    rng = np.random.default_rng(13)
    draws = []
    for _ in range(100):
        sample = rng.integers(len(sizes), size=(100, len(sizes)))
        draws.append(sums[sample].sum(axis=1) / sizes[sample].sum(axis=1))
    low, high = np.percentile(np.concatenate(draws), [2.5, 97.5])
    return {
        "groups": len(sizes),
        "delta": float(np.mean(gains)),
        "low": float(low),
        "high": float(high),
        "fixed": sum(tuned[q]["top1"] > base[q]["top1"] for q in labels),
        "lost": sum(tuned[q]["top1"] < base[q]["top1"] for q in labels),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("tuned", type=Path)
    parser.add_argument("--proxy-dir", type=Path, default=PROXY_DIR)
    parser.add_argument("--output", type=Path, default=RESULTS / "comparison")
    parser.add_argument("--sets", nargs="+", choices=SETS, default=SETS)
    parser.add_argument("--controls", action="store_true", help="Also run BM25 and IBM Granite")
    args = parser.parse_args(argv)
    if args.base.name == args.tuned.name:
        parser.error("Use distinct export folder names for separate result files")
    specs = []
    for baseline, path in [(True, args.base), (False, args.tuned)]:
        check_files(path)
        specs.append(
            {
                "name": path.name,
                "kind": "onnx",
                "model": str(path),
                "threads": 4,
                "open_weight": True,
                "baseline": baseline,
                "notes": sha256_of(path / "manifest.json"),
            }
        )
    if args.controls:
        specs.extend([get_spec("bm25-word"), get_spec("granite")])
    if len({s["name"] for s in specs}) != len(specs):
        parser.error("Model names must be unique")
    for name in args.sets:
        directory = args.proxy_dir / name
        task = load_query_set(directory, split="dev")
        results = []
        for spec in specs:
            path = run_spec(spec, directory, split="dev", results_dir=args.output)
            result = json.loads(path.read_text())
            print(name, spec["name"], result["overall"]["mrr"]["mean"], flush=True)
            results.append(result)
        summary = paired(task, results[0]["per_query"], results[1]["per_query"])
        summary.update(
            base=args.base.name,
            tuned=args.tuned.name,
            files={f.name: sha256_of(f) for f in directory.glob("*.jsonl")},
        )
        print(name, summary, flush=True)
        (args.output / f"{task.name}-comparison.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
