"""Create a reproducible, source-stratified local review sample; never approve data."""

import argparse
import hashlib
import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path

import psutil

from experiments.pilot.clean_existing_hinglish import pair_key
from experiments.pilot.medical_pilot_run import memory_free_percent

ROOT = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"
INPUTS = ("refined-candidates.jsonl", "existing-hinglish/pairs.jsonl", "comi-lingua-screened/pairs.jsonl")


def candidate(row, old):
    if old:
        kind = row.get("kind")
        positive = row.get("answer_containing_passage") if kind == "context_qa" else (
            row.get("text") if kind in {"qa", "translation"} else None
        )
        query = row.get("question")
    else:
        query, positive = row.get("query"), row.get("positive")
    if not isinstance(query, str) or not query.strip() or not isinstance(positive, str) or not positive.strip():
        return None
    return {"source": row["source"], "source_id": str(row["source_id"]), "kind": row["kind"],
            "query": query, "positive": positive, "training_approved": False}


def sample(paths, size, seed):
    if size < 1:
        raise ValueError("Sample size must be positive")
    seen, counts, samples = set(), Counter(), defaultdict(list)
    for path_number, path in enumerate(paths):
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if line_number % 2000 == 0 and (memory_free_percent() < 50 or psutil.cpu_percent() > 80):
                    raise RuntimeError("Resource limit reached")
                row = candidate(json.loads(line), path_number == 0)
                if row is None:
                    continue
                key = pair_key(row["query"], row["positive"])
                if key in seen:
                    continue
                seen.add(key)
                stratum = row["source"] + ":" + row["kind"]
                counts[stratum] += 1
                # Rank each unique pair uniformly; the source row remains the unit of review.
                rank = int.from_bytes(hashlib.sha256(seed.encode() + b"\0" + key).digest(), "big")
                item = (-rank, key.hex(), row)
                heap = samples[stratum]
                if len(heap) < size:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
    rows = []
    for group in sorted(samples):
        for _, key, row in sorted(samples[group], reverse=True):
            rows.append({"sample_id": key, "stratum": group, **row,
                         "review_status": "pending", "decision": None, "reason": ""})
    return rows, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=20)
    parser.add_argument("--seed", default="quality-sample-2026-12-v1")
    parser.add_argument("--output", type=Path, default=ROOT / "quality-sample-v1")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if memory_free_percent() < 65 or psutil.cpu_percent(interval=1) > 60:
        raise RuntimeError("Machine is too busy to start")
    paths = [ROOT / path for path in INPUTS]
    input_hashes = {}
    for path in paths:
        with path.open("rb") as stream:
            input_hashes[str(path.relative_to(ROOT))] = hashlib.file_digest(stream, "sha256").hexdigest()
    rows, counts = sample(paths, args.size, args.seed)
    args.output.mkdir(parents=True)
    with (args.output / "sample.jsonl").open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.output / "manifest.json").write_text(json.dumps({"seed": args.seed, "per_stratum": args.size,
        "unique_pairs": sum(counts.values()), "population_by_stratum": counts, "input_sha256": input_hashes,
        "sampled": len(rows), "status": "pending_review", "unit": "unique normalized pair",
        "note": "Strata are sampled separately; shared source groups can make samples correlated."
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"unique_pairs": sum(counts.values()), "sampled": len(rows), "strata": len(counts)}))


if __name__ == "__main__":
    main()
