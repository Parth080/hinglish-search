"""Measure a lexical baseline on the tiny smoke development set."""

import json
from pathlib import Path

from rank_bm25 import BM25Okapi

from hinglish_search.schema import Doc, Qrel, Query, doc_to_text, read_jsonl
from hinglish_search.text import tokenize

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/train/code-clean-v2/hinge-smoke/proxy/hinge"
OUTPUT = ROOT / "results/hinge-smoke-v1-bm25.json"


def evaluate(data=DATA):
    docs = read_jsonl(data / "docs.jsonl", Doc)
    queries = read_jsonl(data / "queries.jsonl", Query)
    qrels = read_jsonl(data / "qrels.jsonl", Qrel)
    if not docs or not queries or any(q.split != "dev" for q in queries):
        raise ValueError("Expected the nonempty development split")
    gold = {r.query_id: r.doc_id for r in qrels if r.relevance == 2}
    if (
        len(qrels) != len(queries)
        or len(gold) != len(queries)
        or {q.query_id for q in queries} != set(gold)
    ):
        raise ValueError("Expected one positive per development query")
    model = BM25Okapi([tokenize(doc_to_text(doc)) for doc in docs])
    ranks = []
    for query in queries:
        scores = model.get_scores(tokenize(query.text))
        order = sorted(range(len(docs)), key=lambda i: (-scores[i], docs[i].doc_id))
        ranks.append(
            next(i + 1 for i, j in enumerate(order) if docs[j].doc_id == gold[query.query_id])
        )
    return {
        "status": "experimental_smoke_only",
        "queries": len(queries),
        "top1": sum(rank == 1 for rank in ranks),
        "mrr_at_10": sum(1 / rank if rank <= 10 else 0 for rank in ranks) / len(ranks),
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    result = evaluate()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
