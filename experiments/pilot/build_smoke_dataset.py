"""Build an explicitly experimental retrieval smoke set from locally inspected pairs."""

import argparse
import hashlib
import json
from pathlib import Path

from hinglish_search.schema import Doc, Qrel, Query, doc_to_text, write_jsonl
from hinglish_search.text import normalize
from hinglish_search.train.prepare import TrainRow, check_rows

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PAIRS = ROOT / "data/train/code-clean-v2/existing-hinglish/pairs.jsonl"
DEFAULT_SELECTION = ROOT / "data/train/code-clean-v2/hinge-smoke-review-selection.json"
DEFAULT_OUTPUT = ROOT / "data/train/code-clean-v2/hinge-smoke"


def build(pairs_path: Path, selection_path: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    selected = json.loads(selection_path.read_text(encoding="utf-8"))
    if not 10 <= len(selected) <= 100:
        raise ValueError("Smoke selection must contain 10–100 inspected pairs")
    if any(row.get("decision") != "include" for row in selected):
        raise ValueError("Each selected pair needs an explicit local inspection decision")
    selected_keys = {(r["source_id"], r["query"], r["positive"]) for r in selected}
    if len(selected_keys) != len(selected) or len({r["source_id"] for r in selected}) != len(
        selected
    ):
        raise ValueError("Repeated pairs or source groups are not allowed")
    if len({normalize(r["query"]) for r in selected}) != len(selected) or len(
        {normalize(r["positive"]) for r in selected}
    ) != len(selected):
        raise ValueError("Repeated queries or positives are not allowed")
    eligible = set()
    with pairs_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("source") == "hinge" and row.get("training_approved") is False:
                key = (row["source_id"], row["query"], row["positive"])
                if key in selected_keys:
                    eligible.add(key)
    if eligible != selected_keys:
        raise ValueError("Selection contains pairs outside the screened source file")

    ordered = sorted(
        selected,
        key=lambda r: hashlib.sha256(("hinge-smoke-v1:" + r["source_id"]).encode()).digest(),
    )
    dev_count = max(2, len(ordered) // 5)
    dev, train = ordered[:dev_count], ordered[dev_count:]
    docs, train_rows, dev_docs, dev_queries, dev_qrels = [], [], [], [], []
    for split, records in (("dev", dev), ("train", train)):
        for row in records:
            identifier = "hinge-" + row["source_id"]
            doc = Doc(
                doc_id=identifier,
                source_id="hinge",
                domain="parallel-sentences",
                lang="en",
                title="Text",
                text=row["positive"],
                url="https://huggingface.co/datasets/LingoIITGN/HinGE#" + row["source_id"],
                group_id=identifier,
                split="train" if split == "train" else "heldout",
            )
            if split == "train":
                docs.append(doc)
                train_rows.append(
                    TrainRow(
                        anchor=row["query"],
                        positive=doc_to_text(doc),
                        doc_id=identifier,
                        group_id=identifier,
                        negatives=[],
                        negative_doc_ids=[],
                        negative_group_ids=[],
                    )
                )
            else:
                dev_docs.append(doc)
                dev_queries.append(
                    Query(
                        query_id=identifier,
                        text=row["query"],
                        provenance="human-parallel",
                        split="dev",
                    )
                )
                dev_qrels.append(Qrel(query_id=identifier, doc_id=identifier, relevance=2))
    check_rows(train_rows, docs)
    if {d.doc_id for d in docs} & {d.doc_id for d in dev_docs}:
        raise ValueError("Train and dev groups overlap")
    output.mkdir(parents=True)
    dev_path = output / "proxy/hinge"
    dev_path.mkdir(parents=True)
    write_jsonl(output / "docs.jsonl", docs)
    write_jsonl(output / "rows.jsonl", train_rows)
    write_jsonl(dev_path / "docs.jsonl", dev_docs)
    write_jsonl(dev_path / "queries.jsonl", dev_queries)
    write_jsonl(dev_path / "qrels.jsonl", dev_qrels)
    (output / "README.md").write_text(
        "# Experimental Hinglish training smoke set\n\n"
        f"{len(train)} train pairs; {len(dev)} development pairs. "
        "Source: LingoIITGN/HinGE revision e25a10382d9adb77f3a4f03b721fbd0a43c0de4c. "
        "The small parallel-sentence selection was inspected by an assistant, not independently "
        "validated. It is for pipeline testing, not a representative benchmark or final training. "
        "Train and dev use disjoint source groups; semantic overlap can remain.\n",
        encoding="utf-8",
    )
    print(json.dumps({"train": len(train), "dev": len(dev), "status": "experimental_smoke_only"}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.pairs, args.selection, args.output)


if __name__ == "__main__":
    main()
