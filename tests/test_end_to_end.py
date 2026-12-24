"""The whole path on a tiny corpus: build, query set, BM25 score, report, gate.

Its job is to prove the modules fit together, and that an LLM-written set can
never come out the other end looking like a benchmark.
"""

from hinglish_search.corpus.build import build_corpus
from hinglish_search.eval.querysets import load_query_set
from hinglish_search.eval.report import write_report
from hinglish_search.eval.retrievers import build_retriever
from hinglish_search.eval.runner import evaluate, save_result
from hinglish_search.schema import Doc, Qrel, Query, read_jsonl, write_jsonl

TOPICS = {
    "refund": "Income tax refund is usually credited within four to five weeks after e-verification.",
    "pan": "A lost PAN card can be reprinted online by paying a small fee on the portal.",
    "flight": "If an airline cancels your flight it must refund the ticket within seven days.",
    "grievance": "A public grievance can be lodged online and tracked with its registration number.",
}
QUERIES = {
    "refund": "mera income tax refund kab aayega",
    "pan": "pan card kho gaya reprint kaise kare",
    "flight": "flight cancel ho gayi airline refund kitne din me",
    "grievance": "grievance online register karke track kaise kare",
}


def test_tiny_corpus_runs_end_to_end_and_is_stamped_not_a_benchmark(tmp_path):
    raw_dir = tmp_path / "raw"
    write_jsonl(
        raw_dir / "tiny.jsonl",
        [
            Doc(
                doc_id=f"tiny:{name}",
                source_id="tiny",
                domain="test",
                lang="en",
                title=name.title(),
                text=text,
                url=f"https://example.gov.in/{name}",
            )
            for name, text in TOPICS.items()
        ],
    )
    set_dir = tmp_path / "pilot"
    report = build_corpus(["tiny"], [], raw_dir, set_dir / "docs.jsonl", tmp_path / "report.json")
    assert report.documents == len(TOPICS)
    assert all(doc.split for doc in read_jsonl(set_dir / "docs.jsonl", Doc))

    write_jsonl(
        set_dir / "queries.jsonl",
        [
            Query(query_id=name, text=text, provenance="llm-pilot", split="test")
            for name, text in QUERIES.items()
        ],
    )
    write_jsonl(
        set_dir / "qrels.jsonl", [Qrel(query_id=name, doc_id=f"tiny:{name}") for name in QUERIES]
    )

    query_set = load_query_set(set_dir, split="test")
    retriever = build_retriever(
        {"name": "bm25-char", "kind": "bm25", "analyzer": "char", "open_weight": True}
    )
    result = evaluate(retriever, query_set)
    results_dir = tmp_path / "results"
    save_result(result, results_dir)
    report_path = write_report(result["set"], None, results_dir)

    assert result["stamp"].startswith("NOT A BENCHMARK RESULT")
    assert not result["publishable"]
    assert "NOT A BENCHMARK RESULT" in report_path.read_text("utf-8")
