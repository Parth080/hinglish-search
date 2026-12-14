"""Inspect candidate training negatives. This is a training diagnostic only."""

import argparse
import json
from pathlib import Path

import numpy as np

from hinglish_search.eval.specs import get_spec
from hinglish_search.paths import TRAIN_DIR
from hinglish_search.schema import Doc, doc_to_text, read_jsonl, write_jsonl
from hinglish_search.serve.encoder import OnnxEncoder, check_files, read_manifest, sha256_of
from hinglish_search.train.prepare import TrainRow, check_rows, require_open_weight


def report(rows, docs, scores):
    ids = {d.doc_id: i for i, d in enumerate(docs)}
    if scores.shape != (len(rows), len(docs)) or not np.isfinite(scores).all():
        raise ValueError("Invalid scores")
    q = np.arange(len(rows))
    pos = np.array([ids[r.doc_id] for r in rows])
    neg = np.array([ids[r.negative_doc_ids[0]] for r in rows])
    if any(r.negatives != [doc_to_text(docs[j])] for r, j in zip(rows, neg, strict=True)):
        raise ValueError("Wrong negative text")
    titles = np.array([d.title for d in docs])
    entity = titles[pos] != titles[neg]
    margin = scores[q, pos] - scores[q, neg]
    winners = scores.argmax(axis=1)
    return {
        "rows": len(rows),
        "correct_first": int((winners == pos).sum()),
        "wrong_service": int((titles[winners] != titles[pos]).sum()),
        "wrong_policy_same_service": int(
            ((titles[winners] == titles[pos]) & (winners != pos)).sum()
        ),
        "pairs": {
            name: {
                "n": int(mask.sum()),
                "negative_wins": int((margin[mask] < 0).sum()),
                "ties": int((margin[mask] == 0).sum()),
                "median_margin": float(np.median(margin[mask])),
            }
            for name, mask in [("entity", entity), ("intent", ~entity)]
            if mask.any()
        },
    }


def mine(rows, docs, scores):
    """Pick the strongest competitor of the assigned kind within the same domain."""
    by_id = {d.doc_id: d for d in docs}
    selected = []
    for row, values in zip(rows, scores, strict=True):
        pos = by_id[row.doc_id]
        entity = by_id[row.negative_doc_ids[0]].title != pos.title
        candidates = []
        for index, d in enumerate(docs):
            if d.domain != pos.domain or d.split != "train" or d.group_id == pos.group_id:
                continue
            same_policy = d.doc_id.rsplit("-", 1)[-1] == pos.doc_id.rsplit("-", 1)[-1]
            if (d.title != pos.title) == entity and same_policy == entity:
                candidates.append(index)
        if len(candidates) != 3:
            raise ValueError("Expected three alternatives of the assigned kind")
        neg = docs[max(candidates, key=values.__getitem__)]
        selected.append(
            row.model_copy(
                update={
                    "negative_doc_ids": [neg.doc_id],
                    "negative_group_ids": [neg.group_id],
                    "negatives": [doc_to_text(neg)],
                }
            )
        )
    check_rows(selected, docs)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--seed", type=Path, default=TRAIN_DIR / "v2-seed")
    parser.add_argument(
        "--mine", action="store_true", help="Save harder negatives using the base checkpoint"
    )
    args = parser.parse_args()
    audit = json.loads((args.seed / "audit.json").read_text())
    for name in ["docs.jsonl", "rows.jsonl"]:
        if sha256_of(args.seed / name) != audit["files"][name]:
            raise ValueError("Seed changed")
    docs = read_jsonl(args.seed / "docs.jsonl", Doc)
    rows = read_jsonl(args.seed / "rows.jsonl", TrainRow)
    check_rows(rows, docs)
    check_files(args.model)
    encoder = OnnxEncoder(args.model, threads=1)
    passages = list(map(doc_to_text, docs))
    if encoder.count_truncated_documents(passages):
        raise ValueError("Truncated seed passage")
    vectors = encoder.encode_documents(passages, batch_size=4)
    queries = encoder.encode_queries([r.anchor for r in rows])
    scores = queries @ vectors.T
    result = {
        "model": args.model.name,
        "manifest": sha256_of(args.model / "manifest.json"),
        **report(rows, docs, scores),
    }
    if args.mine:
        source = read_manifest(args.model)["source_model"]
        if source != "embeddinggemma-2":
            raise ValueError("Use the frozen base to mine seed negatives")
        require_open_weight(get_spec(source))
        selected = mine(rows, docs, scores)
        result["mined"] = report(selected, docs, scores)
        result["changed"] = sum(
            x.negative_doc_ids != y.negative_doc_ids for x, y in zip(rows, selected, strict=True)
        )
        path = args.seed / "mined.jsonl"
        write_jsonl(path, selected)
        result["mined_sha256"] = sha256_of(path)
        result["input_files"] = audit["files"]
        (args.seed / "mining.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
