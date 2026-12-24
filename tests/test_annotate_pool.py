import gc
import json
import weakref

import pytest

from hinglish_search.annotate.pool import (
    DEFAULT_RETRIEVERS,
    POOL_DEPTH,
    _find_spec,
    configured_retrievers,
    file_sha256,
    pool_queries,
    shuffled,
    write_pool,
)
from hinglish_search.annotate.store import (
    JUDGMENTS_FROZEN,
    POOL_META_NAME,
    POOL_NAME,
    StageError,
    Store,
)
from hinglish_search.schema import Query, write_jsonl
from hinglish_search.testset import MANIFEST_NAME, QUERIES_NAME, _sha256, freeze_queries
from test_annotate_support import FakeRetriever, judging_set, make_doc, write_queries


def query(query_id: str, text: str) -> Query:
    return Query(query_id=query_id, text=text, provenance="human", author="chai")


def docs(count: int) -> list:
    return [make_doc(f"d{index}") for index in range(count)]


def frozen(tmp_path) -> tuple[Store, object]:
    store = Store(tmp_path / "set")
    docs_path = tmp_path / "docs.jsonl"
    write_jsonl(docs_path, docs(12))
    write_queries(store, {"chai": ["mera paisa", "paisa wapas"]})
    freeze_queries("v1.0", store.directory)
    return store, docs_path


def test_the_defaults_are_the_agreed_systems():
    assert DEFAULT_RETRIEVERS[:4] == (
        "bm25-char",
        "intfloat/multilingual-e5-small",
        "BAAI/bge-m3",
        "google/embeddinggemma-2",
    )
    assert len(DEFAULT_RETRIEVERS) == 5
    assert POOL_DEPTH == 5


def test_the_pool_is_the_union_of_every_retrievers_top_results():
    rows = pool_queries(
        [query("q1", "mera paisa")],
        docs(12),
        [
            FakeRetriever("one", {"mera paisa": ["d1", "d2", "d3"]}),
            FakeRetriever("two", {"mera paisa": ["d3", "d4"]}),
        ],
    )
    assert sorted(rows[0].doc_ids) == ["d1", "d2", "d3", "d4"]


def test_a_document_found_twice_appears_once():
    rows = pool_queries(
        [query("q1", "x")],
        docs(3),
        [FakeRetriever("one", {"x": ["d1"]}), FakeRetriever("two", {"x": ["d1"]})],
    )
    assert rows[0].doc_ids == ["d1"]


def test_each_retriever_is_asked_for_the_depth_and_indexes_everything():
    retriever = FakeRetriever("one")
    pool_queries([query("q1", "x")], docs(4), [retriever], depth=3)
    assert retriever.depths == [3]
    assert len(retriever.indexed) == 4


def test_results_past_the_depth_are_cut():
    ranking = [f"d{index}" for index in range(9)]
    rows = pool_queries([query("q1", "x")], docs(9), [FakeRetriever("one", {"x": ranking})], 5)
    assert sorted(rows[0].doc_ids) == ranking[:5]


def test_the_order_holds_no_trace_of_rank_or_system():
    one = FakeRetriever("one", {"x": ["d1", "d2", "d3"]})
    two = FakeRetriever("two", {"x": ["d7", "d8", "d9"]})
    forward = pool_queries([query("q1", "x")], docs(10), [one, two])
    backward = pool_queries([query("q1", "x")], docs(10), [two, one])
    assert forward == backward

    reversed_ranks = FakeRetriever("one", {"x": ["d3", "d2", "d1"]})
    other = pool_queries([query("q1", "x")], docs(10), [reversed_ranks, two])
    assert other == forward


def test_the_shuffle_is_not_sorted_and_differs_by_query():
    doc_ids = [f"d{index:02d}" for index in range(30)]
    assert shuffled("q1", doc_ids) != sorted(doc_ids)
    assert shuffled("q1", doc_ids) != shuffled("q2", doc_ids)


def test_the_shuffle_is_fixed():
    doc_ids = [f"d{index:02d}" for index in range(8)]
    assert shuffled("q1", doc_ids) == shuffled("q1", list(reversed(doc_ids)))
    # Worked out by hand from the documented hash, so a change of salt or method shows.
    assert shuffled("q1", ["a", "b", "c", "d"]) == ["d", "a", "b", "c"]


def test_each_model_is_released_before_the_next_is_built():
    alive_at_build = []
    first_ref = []

    def retrievers():
        first = FakeRetriever("one")
        first_ref.append(weakref.ref(first))
        yield first
        del first
        gc.collect()
        alive_at_build.append(first_ref[0]() is not None)
        yield FakeRetriever("two")

    pool_queries([query("q1", "x")], docs(2), retrievers())
    assert alive_at_build == [False]


def test_an_unknown_document_from_a_retriever_stops_the_run():
    with pytest.raises(ValueError, match="unknown documents"):
        pool_queries([query("q1", "x")], docs(2), [FakeRetriever("one", {"x": ["ghost"]})])


def test_a_retriever_that_drops_a_query_stops_the_run():
    class Short(FakeRetriever):
        def search(self, queries, k):
            return []

    with pytest.raises(ValueError, match="0 rankings for 1 queries"):
        pool_queries([query("q1", "x")], docs(2), [Short("one")])


def test_pooling_before_the_freeze_is_refused_and_no_model_is_touched(tmp_path):
    store = Store(tmp_path / "set")
    docs_path = tmp_path / "docs.jsonl"
    write_jsonl(docs_path, docs(3))
    write_queries(store, {"chai": ["mera paisa"]})
    retriever = FakeRetriever("one")

    with pytest.raises(StageError, match="not frozen"):
        write_pool(store, [retriever], ["one"], docs_path)
    assert retriever.indexed == []
    assert not store.path(POOL_NAME).exists()


def test_pooling_queries_edited_after_the_freeze_is_refused(tmp_path):
    store, docs_path = frozen(tmp_path)
    rows = store.queries()
    rows[0] = rows[0].model_copy(update={"text": "badla hua sawal"})
    store.replace(QUERIES_NAME, rows)

    with pytest.raises(StageError, match="changed after the freeze"):
        write_pool(store, [FakeRetriever("one")], ["one"], docs_path)


def test_pooling_after_the_judgments_freeze_is_refused(tmp_path):
    store, docs_path = frozen(tmp_path)
    manifest = store.manifest() | {"stage": JUDGMENTS_FROZEN}
    store.path(MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(StageError, match="cannot change"):
        write_pool(store, [FakeRetriever("one")], ["one"], docs_path)


def test_pooling_needs_a_corpus(tmp_path):
    store, _ = frozen(tmp_path)
    with pytest.raises(StageError, match="No corpus"):
        write_pool(store, [FakeRetriever("one")], ["one"], tmp_path / "missing.jsonl")


def test_a_pool_is_not_replaced_quietly(tmp_path):
    store, docs_path = frozen(tmp_path)
    write_pool(store, [FakeRetriever("one", {"mera paisa": ["d1"]})], ["one"], docs_path)
    second = FakeRetriever("two", {"mera paisa": ["d2"]})

    with pytest.raises(StageError, match="already exists"):
        write_pool(store, [second], ["two"], docs_path)
    assert store.pool()["q0001"] == ["d1"]

    write_pool(store, [second], ["two"], docs_path, overwrite=True)
    assert store.pool()["q0001"] == ["d2"]


def test_the_pool_file_tells_judges_nothing_but_ids(tmp_path):
    store, docs_path = frozen(tmp_path)
    write_pool(store, [FakeRetriever("secret-system", {"mera paisa": ["d1"]})], ["x"], docs_path)
    for line in store.path("pool.jsonl").read_text(encoding="utf-8").splitlines():
        assert set(json.loads(line)) == {"query_id", "doc_ids"}
    assert "secret-system" not in store.path(POOL_NAME).read_text(encoding="utf-8")


def test_the_record_names_systems_as_a_group_and_no_document(tmp_path):
    store, docs_path = frozen(tmp_path)
    names = ["one", "two"]
    record = write_pool(
        store,
        [
            FakeRetriever("one", {"mera paisa": ["d1"]}),
            FakeRetriever("two", {"paisa wapas": ["d2"]}),
        ],
        names,
        docs_path,
    )
    assert record["retrievers"] == names
    assert (record["n_queries"], record["n_pairs"]) == (2, 2)
    assert record["depth"] == POOL_DEPTH
    saved = store.path(POOL_META_NAME).read_text(encoding="utf-8")
    assert json.loads(saved) == record
    assert "d1" not in saved


def test_the_record_uses_the_same_corpus_digest_as_the_freeze(tmp_path):
    store, docs_path = frozen(tmp_path)
    record = write_pool(store, [FakeRetriever("one")], ["one"], docs_path)
    assert record["corpus_sha256"] == _sha256(docs_path) == file_sha256(docs_path)


def test_a_query_moved_to_no_answer_stays_in_a_repeated_pool(tmp_path):
    built = judging_set(tmp_path, {"mera paisa": ["d1"], "paisa wapas": ["d2"]})
    store = built.store
    moved, kept = store.queries()
    store.replace(QUERIES_NAME, [kept])
    store.append("no_answer.jsonl", moved)
    write_pool(
        store,
        [FakeRetriever("one", {"mera paisa": ["d1"], "paisa wapas": ["d2"]})],
        ["one"],
        built.docs_path,
        overwrite=True,
    )
    assert set(store.pool()) == {moved.query_id, kept.query_id}


def test_a_spec_is_found_by_name_or_by_model():
    specs = [{"name": "e5", "model": "intfloat/e5"}, {"name": "bm25-char"}]
    assert _find_spec(specs, "e5") is specs[0]
    assert _find_spec(specs, "intfloat/e5") is specs[0]
    assert _find_spec(specs, "bm25-char") is specs[1]


def test_an_unknown_name_fails_before_any_model_is_built(monkeypatch):
    from hinglish_search.eval import retrievers, specs

    built = []
    monkeypatch.setattr(specs, "load_specs", lambda: [{"name": "bm25-char", "kind": "bm25"}])
    monkeypatch.setattr(retrievers, "build_retriever", built.append)

    with pytest.raises(ValueError, match="no retriever named 'typo'"):
        list(configured_retrievers(["bm25-char", "typo"]))
    assert built == []


def test_retrievers_are_built_one_at_a_time(monkeypatch):
    from hinglish_search.eval import retrievers, specs

    built = []
    monkeypatch.setattr(specs, "load_specs", lambda: [{"name": "one"}, {"name": "two"}])
    monkeypatch.setattr(retrievers, "build_retriever", lambda spec: built.append(spec["name"]))

    stream = configured_retrievers(["one", "two"])
    next(stream)
    assert built == ["one"]
    next(stream)
    assert built == ["one", "two"]


def test_the_default_names_all_exist_in_the_real_config():
    from hinglish_search.eval.specs import load_specs

    specs = load_specs()
    for name in DEFAULT_RETRIEVERS:
        assert _find_spec(specs, name)["open_weight"] is True


def test_real_bm25_works_through_the_agreed_interface(tmp_path):
    from hinglish_search.eval.retrievers import build_retriever
    from hinglish_search.eval.specs import get_spec

    # BM25 needs a few documents: with two, a term found in one has an IDF of zero.
    corpus = [
        make_doc(f"other{index}", title="Baggage", text="Carry on board.") for index in range(4)
    ]
    corpus.append(
        make_doc("match", title="Refund status", text="How to check your refund status online.")
    )
    retriever = build_retriever(get_spec("bm25-char"))
    rows = pool_queries([query("q1", "refund status")], corpus, [retriever], depth=1)
    assert rows[0].doc_ids == ["match"]
