import json

import pytest

from hinglish_search.schema import Doc, Qrel, Query, read_jsonl, write_jsonl
from hinglish_search.testset import (
    MANIFEST_NAME,
    MAX_WRITER_SHARE,
    MIN_HELDOUT_TEST_QUERIES,
    MIN_PUBLISHABLE_TEST_QUERIES,
    NO_ANSWER_NAME,
    QRELS_NAME,
    QUERIES_NAME,
    assign_query_splits,
    check_gate,
    freeze_judgments,
    freeze_queries,
    heldout_test_query_ids,
    query_text_fingerprint,
    validate_queries,
    validate_testset,
)

WRITERS = ("w1", "w2", "w3")


def doc(doc_id: str, split: str = "heldout", group: str | None = None) -> Doc:
    return Doc(
        doc_id=doc_id,
        source_id="s",
        domain="tax",
        lang="en",
        title="t",
        text="x",
        url=f"https://example.gov.in/{doc_id}",
        group_id=group or doc_id,
        split=split,
    )


def query(
    query_id: str,
    text: str | None = None,
    provenance: str = "human",
    author: str | None = "w1",
    split: str | None = None,
) -> Query:
    return Query(
        query_id=query_id,
        text=text or f"query {query_id}",
        provenance=provenance,
        author=author,
        split=split,
    )


def build(tmp_path, count: int, provenance: str = "human", writers=WRITERS, doc_split="heldout"):
    """Write a set with one answer per query, and return its paths."""
    set_dir = tmp_path / "set"
    docs_path = tmp_path / "docs.jsonl"
    write_jsonl(docs_path, [doc(f"d{i}", doc_split) for i in range(count)])
    write_jsonl(
        set_dir / QUERIES_NAME,
        [
            query(f"q{i}", provenance=provenance, author=writers[i % len(writers)])
            for i in range(count)
        ],
    )
    write_jsonl(
        set_dir / QRELS_NAME, [Qrel(query_id=f"q{i}", doc_id=f"d{i}") for i in range(count)]
    )
    return set_dir, docs_path


def freeze_all(set_dir, docs_path, version="v1.0"):
    freeze_queries(version, set_dir)
    return freeze_judgments(set_dir, docs_path)


def test_validate_passes_a_clean_set():
    assert validate_testset([query("q1")], [Qrel(query_id="q1", doc_id="d1")], [doc("d1")]) == []


def test_validate_catches_every_problem():
    queries = [query("q1", "same text"), query("q1", "Same  Text"), query("q2")]
    qrels = [
        Qrel(query_id="q1", doc_id="missing"),
        Qrel(query_id="ghost", doc_id="d1"),
        Qrel(query_id="ghost", doc_id="d1"),
    ]
    problems = "\n".join(validate_testset(queries, qrels, [doc("d1")]))
    assert "duplicate query id" in problems
    assert "duplicate query text" in problems
    assert "unknown document" in problems
    assert "unknown query" in problems
    assert "duplicate judgment" in problems
    assert "no answering document: q2" in problems


def test_only_negative_judgments_means_no_answer():
    problems = validate_testset(
        [query("q1")], [Qrel(query_id="q1", doc_id="d1", relevance=0)], [doc("d1")]
    )
    assert problems == ["query has no answering document: q1"]


def test_human_query_needs_a_writer():
    assert "no writer pseudonym" in validate_queries([query("q1", author=None)])[0]
    assert validate_queries([query("q1", provenance="llm-pilot", author=None)]) == []


def test_split_is_repeatable_and_roughly_a_fifth():
    queries = [query(f"q{i}") for i in range(2000)]
    qrels = [Qrel(query_id=f"q{i}", doc_id=f"d{i}") for i in range(2000)]
    first = assign_query_splits(queries, qrels, {})
    second = assign_query_splits(queries, qrels, {})
    assert [item.split for item in first] == [item.split for item in second]
    share = sum(item.split == "dev" for item in first) / len(first)
    assert 0.17 < share < 0.23


def test_queries_sharing_an_answer_stay_together():
    queries = [query(f"q{i}") for i in range(300)]
    qrels = [Qrel(query_id=f"q{i}", doc_id=f"d{i}") for i in range(300)]
    groups = {f"d{i}": f"g{i % 50}" for i in range(300)}
    split = assign_query_splits(queries, qrels, groups)
    sides: dict[str, set[str]] = {}
    for index, item in enumerate(split):
        sides.setdefault(f"g{index % 50}", set()).add(item.split)
    assert all(len(side) == 1 for side in sides.values())
    assert {item.split for item in split} == {"dev", "test"}


def test_queries_chained_through_a_shared_answer_stay_together():
    queries = [query("a"), query("b"), query("c")]
    qrels = [
        Qrel(query_id="a", doc_id="d1"),
        Qrel(query_id="b", doc_id="d1"),
        Qrel(query_id="b", doc_id="d2"),
        Qrel(query_id="c", doc_id="d2"),
    ]
    split = assign_query_splits(queries, qrels, {})
    assert len({item.split for item in split}) == 1


def test_a_negative_judgment_does_not_tie_queries_together():
    # One popular wrong document, judged for every query, must not drag them all
    # onto the same side of the split.
    queries = [query(f"q{i}") for i in range(200)]
    qrels = [Qrel(query_id=f"q{i}", doc_id=f"own{i}") for i in range(200)]
    qrels += [Qrel(query_id=f"q{i}", doc_id="popular", relevance=0) for i in range(200)]
    split = assign_query_splits(queries, qrels, {})
    assert {item.split for item in split} == {"dev", "test"}


def test_full_freeze_then_gate_passes(tmp_path):
    set_dir, docs_path = build(tmp_path, 500)
    manifest = freeze_all(set_dir, docs_path)
    assert manifest["n_queries"] == 500
    assert manifest["n_dev"] + manifest["n_test"] == 500
    assert manifest["n_test"] >= MIN_PUBLISHABLE_TEST_QUERIES
    gate = check_gate(set_dir, docs_path)
    assert gate.publishable, gate.reasons
    assert gate.stamp == "Frozen human-written benchmark."


def test_judging_before_freezing_queries_is_refused(tmp_path):
    set_dir, docs_path = build(tmp_path, 10)
    with pytest.raises(FileNotFoundError, match="freeze_queries"):
        freeze_judgments(set_dir, docs_path)


def test_editing_a_query_after_freezing_is_refused(tmp_path):
    set_dir, docs_path = build(tmp_path, 10)
    freeze_queries("v1.0", set_dir)
    rows = read_jsonl(set_dir / QUERIES_NAME, Query)
    rows[0] = rows[0].model_copy(update={"text": "a better query seen after looking at results"})
    write_jsonl(set_dir / QUERIES_NAME, rows)
    with pytest.raises(ValueError, match="changed after they were frozen"):
        freeze_judgments(set_dir, docs_path)


def test_moving_a_query_to_no_answer_is_not_an_edit(tmp_path):
    set_dir, docs_path = build(tmp_path, 12)
    freeze_queries("v1.0", set_dir)
    rows = read_jsonl(set_dir / QUERIES_NAME, Query)
    write_jsonl(set_dir / QUERIES_NAME, rows[1:])
    write_jsonl(set_dir / NO_ANSWER_NAME, rows[:1])
    judged = [row for row in read_jsonl(set_dir / QRELS_NAME, Qrel) if row.query_id != "q0"]
    write_jsonl(set_dir / QRELS_NAME, judged)
    manifest = freeze_judgments(set_dir, docs_path)
    assert manifest["n_no_answer"] == 1
    assert manifest["n_queries"] == 12


def test_deleting_a_query_after_freezing_is_refused(tmp_path):
    set_dir, docs_path = build(tmp_path, 12)
    freeze_queries("v1.0", set_dir)
    rows = read_jsonl(set_dir / QUERIES_NAME, Query)
    write_jsonl(set_dir / QUERIES_NAME, rows[1:])
    judged = [row for row in read_jsonl(set_dir / QRELS_NAME, Qrel) if row.query_id != "q0"]
    write_jsonl(set_dir / QRELS_NAME, judged)
    with pytest.raises(ValueError, match="changed after they were frozen"):
        freeze_judgments(set_dir, docs_path)


def test_fingerprint_ignores_the_split_but_not_the_text():
    plain = [query("q1")]
    assert query_text_fingerprint(plain) == query_text_fingerprint([query("q1", split="test")])
    assert query_text_fingerprint(plain) != query_text_fingerprint([query("q1", "changed")])


def test_refreezing_needs_an_explicit_overwrite(tmp_path):
    set_dir, docs_path = build(tmp_path, 10)
    freeze_all(set_dir, docs_path)
    with pytest.raises(FileExistsError):
        freeze_queries("v1.0", set_dir)
    freeze_queries("v1.1", set_dir, overwrite=True)


def test_gate_rejects_a_missing_set(tmp_path):
    gate = check_gate(tmp_path / "nothing", tmp_path / "docs.jsonl")
    assert not gate.publishable
    assert "NOT A BENCHMARK RESULT" in gate.stamp


def test_gate_rejects_an_unfrozen_set(tmp_path):
    set_dir, docs_path = build(tmp_path, 500)
    assert "not frozen" in check_gate(set_dir, docs_path).reasons


def test_gate_rejects_a_set_frozen_only_at_stage_one(tmp_path):
    set_dir, docs_path = build(tmp_path, 500)
    freeze_queries("v1.0", set_dir)
    assert "judgments not frozen" in check_gate(set_dir, docs_path).reasons


def test_gate_rejects_llm_written_queries_even_when_frozen(tmp_path):
    set_dir, docs_path = build(tmp_path, 500, provenance="llm-pilot")
    freeze_all(set_dir, docs_path)
    gate = check_gate(set_dir, docs_path)
    assert not gate.publishable
    assert any("not written by people" in reason for reason in gate.reasons)


def test_gate_rejects_a_proxy_set_as_the_benchmark(tmp_path):
    set_dir, docs_path = build(tmp_path, 500, provenance="human-parallel")
    freeze_all(set_dir, docs_path)
    assert not check_gate(set_dir, docs_path).publishable


def test_gate_rejects_a_set_that_is_too_small(tmp_path):
    set_dir, docs_path = build(tmp_path, 50)
    freeze_all(set_dir, docs_path)
    assert any("test queries" in reason for reason in check_gate(set_dir, docs_path).reasons)


def test_gate_rejects_a_single_writer(tmp_path):
    set_dir, docs_path = build(tmp_path, 500, writers=("only",))
    freeze_all(set_dir, docs_path)
    assert any("only 1 writers" in reason for reason in check_gate(set_dir, docs_path).reasons)


def test_gate_rejects_one_writer_dominating(tmp_path):
    set_dir, docs_path = build(tmp_path, 500, writers=("a", "a", "a", "a", "b", "c"))
    freeze_all(set_dir, docs_path)
    assert 4 / 6 > MAX_WRITER_SHARE
    assert any("more than" in reason for reason in check_gate(set_dir, docs_path).reasons)


def test_gate_rejects_too_few_queries_on_heldout_documents(tmp_path):
    set_dir, docs_path = build(tmp_path, 500, doc_split="train")
    freeze_all(set_dir, docs_path)
    assert any("held-out" in reason for reason in check_gate(set_dir, docs_path).reasons)


def test_heldout_count_uses_only_test_queries_with_positive_judgments():
    queries = [query("t1", split="test"), query("t2", split="test"), query("d1", split="dev")]
    qrels = [
        Qrel(query_id="t1", doc_id="unseen"),
        Qrel(query_id="t2", doc_id="unseen", relevance=0),
        Qrel(query_id="t2", doc_id="seen"),
        Qrel(query_id="d1", doc_id="unseen"),
    ]
    docs = [doc("unseen", "heldout"), doc("seen", "train")]
    assert heldout_test_query_ids(queries, qrels, docs) == {"t1"}
    assert MIN_HELDOUT_TEST_QUERIES <= MIN_PUBLISHABLE_TEST_QUERIES


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        (QUERIES_NAME, "queries changed"),
        (QRELS_NAME, "judgments changed"),
        ("corpus", "corpus changed"),
    ],
)
def test_gate_notices_edits_after_freezing(tmp_path, target, expected):
    set_dir, docs_path = build(tmp_path, 500)
    freeze_all(set_dir, docs_path)
    path = docs_path if target == "corpus" else set_dir / target
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("\n")
    gate = check_gate(set_dir, docs_path)
    assert not gate.publishable
    assert any(expected in reason for reason in gate.reasons)


def test_manifest_records_writers_and_all_hashes(tmp_path):
    set_dir, docs_path = build(tmp_path, 12)
    freeze_all(set_dir, docs_path)
    manifest = json.loads((set_dir / MANIFEST_NAME).read_text())
    assert {"queries_sha256", "qrels_sha256", "corpus_sha256"} <= set(manifest)
    assert manifest["writers"] == {"w1": 4, "w2": 4, "w3": 4}
