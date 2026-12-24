"""Score a local ONNX export on public benchmark files without changing their text.

Use python -m hinglish_search.eval.public --help. These are evaluation-only sets.
Keep their passages and judgments separate from the official human FAQ benchmark.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hinglish_search.metrics import mean_scores, score_run
from hinglish_search.paths import PROXY_DIR, RESULTS
from hinglish_search.schema import Query, write_jsonl
from hinglish_search.serve.encoder import OnnxEncoder, check_files, sha256_of

BHARAT = "eulogik/bharat-retrieval-benchmark"
RETRIEVAL = "rahul27474/hinglish-retrieval-bench"
COUNTS = {
    "bharat": (100, 100),
    "hinglish": (3626, 5439),
    "hindi": (3626, 1813),
    "english": (3626, 1813),
}


@dataclass
class Task:
    docs: dict[str, str]
    queries: dict[str, str]
    gold: dict[str, dict[str, int]]

    def validate(self):
        if not self.docs or not self.queries or self.gold.keys() != self.queries.keys():
            raise ValueError("Expected documents and a judgment set for every query")
        for texts in (self.docs, self.queries):
            for key, text in texts.items():
                if not key.strip() or not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Missing ID or text at {key!r}")
        for qid, grades in self.gold.items():
            if not grades.keys() <= self.docs.keys():
                raise ValueError(f"Unknown document for {qid}")
            if not set(grades.values()) <= {0, 1, 2} or 2 not in grades.values():
                raise ValueError(f"Expected a grade 2 answer and grades in 0..2 for {qid}")


def files_for(name):
    if name == "bharat":
        return BHARAT, ["data/indic_cross_script.jsonl"]
    if name not in COUNTS:
        raise ValueError(f"Unknown task {name}")
    return RETRIEVAL, ["corpus.jsonl", f"queries_{name}.jsonl", f"qrels_{name}.tsv"]


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def texts(path):
    output = {}
    for row in rows(path):
        identifier = row["_id"]
        if not isinstance(identifier, (str, int)) or str(identifier) in output:
            raise ValueError(f"Invalid or duplicate ID in {path.name}: {identifier}")
        output[str(identifier)] = row["text"]
    return output


def load_task(name, folder):
    _, paths = files_for(name)
    paths = [folder / path for path in paths]
    if name == "bharat":
        pairs = {str(i): row for i, row in enumerate(rows(paths[0]))}
        task = Task(
            {i: row["passage"] for i, row in pairs.items()},
            {i: row["query"] for i, row in pairs.items()},
            {i: {i: 2} for i in pairs},
        )
    else:
        gold = {}
        with paths[2].open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                grades = gold.setdefault(row["query-id"], {})
                did = row["corpus-id"]
                if did in grades:
                    raise ValueError(f"Duplicate judgment for {did}")
                grades[did] = int(row["score"])
        task = Task(texts(paths[0]), texts(paths[1]), gold)
    task.validate()
    return task


def summarize(task: Task, ranking: dict[str, list[str]]) -> dict:
    """Keep official graded metrics separate from stricter diagnostic scores.

    The same string can have several query IDs with different grade-2 targets.
    Average its row scores before averaging over distinct strings. An identical
    input always gets one first result, so its best possible exact score equals
    the largest number of rows that agree on any one grade-2 document.
    """
    if ranking.keys() != task.queries.keys():
        raise ValueError("Rankings must match query IDs exactly")
    scores = score_run(ranking, task.gold)
    targets = defaultdict(Counter)
    ndcg = defaultdict(list)
    exact = 0
    hit5 = 0
    for qid, text in task.queries.items():
        grades = task.gold[qid]
        targets[text].update(doc for doc, grade in grades.items() if grade == 2)
        ndcg[text].append(scores[qid].ndcg)
        ranked = ranking[qid]
        exact += int(bool(ranked) and grades.get(ranked[0]) == 2)
        hit5 += any(grades.get(doc, 0) > 0 for doc in ranked[:5])
    n = len(scores)
    return {
        "overall": mean_scores(scores),
        "hit_at_5": hit5 / n,
        "diagnostics": {
            "distinct_query_texts": len(ndcg),
            "equal_text_ndcg": float(np.mean([np.mean(values) for values in ndcg.values()])),
            "grade2_top1": exact / n,
            "grade2_top1_ceiling": sum(max(counts.values()) for counts in targets.values()) / n,
        },
        "per_query": {qid: vars(value) for qid, value in scores.items()},
    }


def evaluate(task, encoder):
    """Score raw passages with the model's saved prompts. Tie-break by ID."""
    task.validate()
    ids = sorted(task.docs)
    docs = [task.docs[i] for i in ids]
    vectors = encoder.encode_documents(docs)
    if not np.isfinite(vectors).all() or (np.linalg.norm(vectors, axis=1) == 0).any():
        raise ValueError("Invalid document embeddings")
    ranking = {}
    qids = sorted(task.queries)
    for start in range(0, len(qids), 64):
        batch = qids[start : start + 64]
        queries = encoder.encode_queries([task.queries[i] for i in batch])
        if not np.isfinite(queries).all() or (np.linalg.norm(queries, axis=1) == 0).any():
            raise ValueError("Invalid query embeddings")
        order = np.argsort(-(queries @ vectors.T), axis=1, kind="stable")[:, :10]
        for qid, match in zip(batch, order, strict=True):
            ranking[qid] = [ids[i] for i in match]
    return summarize(task, ranking) | {
        "truncated_documents": encoder.count_truncated_documents(docs)
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=COUNTS)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument(
        "--local", type=Path, help="Existing dataset root instead of a Hub download"
    )
    parser.add_argument("--revision", help="Hub commit, branch or tag")
    parser.add_argument("--output", type=Path, default=RESULTS / "public")
    args = parser.parse_args(argv)
    if args.local and args.revision:
        parser.error("--revision applies only to Hub downloads")
    repo, paths = files_for(args.name)
    folder = args.local
    if folder is None:
        from huggingface_hub import snapshot_download

        folder = Path(
            snapshot_download(
                repo, repo_type="dataset", revision=args.revision, allow_patterns=paths, token=False
            )
        )
    task = load_task(args.name, folder)
    if (len(task.docs), len(task.queries)) != COUNTS[args.name]:
        raise ValueError("Dataset size changed. Inspect this revision before scoring.")
    hashes = {p: sha256_of(folder / p) for p in paths}
    version = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    # Only query text is visible to the training leak filter. No qrels means
    # training.selection_sets cannot use the external test set for tuning.
    guard = PROXY_DIR / "external" / args.name / version / "queries.jsonl"
    write_jsonl(
        guard,
        [
            Query(query_id=q, text=t, provenance="external", split="test")
            for q, t in task.queries.items()
        ],
    )
    for model in args.models:
        check_files(model)
        digest = sha256_of(model / "manifest.json")
        result = evaluate(task, OnnxEncoder(model))
        result.update(
            dataset=repo,
            revision=folder.name if args.local is None else None,
            files=hashes,
            model=model.name,
            manifest_sha256=digest,
            k=10,
            publishable=False,
            stamp="External evaluation only",
        )
        dest = args.output / args.name / version / f"{digest[:16]}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(model.name, result["overall"], result["diagnostics"], dest, flush=True)


if __name__ == "__main__":
    main()
