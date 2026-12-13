import pytest

from hinglish_search.annotate.judging import (
    DONE,
    NEEDS_ANSWER,
    OPEN,
    Corpus,
    JudgingDocs,
    judging_progress,
    mark_no_answer,
    next_view,
    query_view,
    restore_query,
    save_judgment,
    search_view,
    second_sample,
)
from hinglish_search.annotate.store import (
    JUDGMENTS_FROZEN,
    NO_ANSWER_QRELS_NAME,
    NotFound,
    Refused,
    StageError,
)
from hinglish_search.eval.querysets import load_query_set
from hinglish_search.schema import doc_to_text, write_jsonl
from hinglish_search.testset import (
    MANIFEST_NAME,
    NO_ANSWER_NAME,
    QRELS_NAME,
    QUERIES_NAME,
    freeze_judgments,
    query_text_fingerprint,
    validate_testset,
)
from test_annotate_support import judging_set, make_doc

Q1, Q2 = "q0001", "q0002"
POOL = {"mera paisa kab aayega": ["d1", "d2", "d3"], "flight cancel ho gayi": ["d3", "d4"]}


@pytest.fixture
def built(tmp_path):
    return judging_set(tmp_path, POOL)


def judge_all(built, query_id: str, grades: dict[str, int], judge: str = "anu") -> None:
    for doc_id, relevance in grades.items():
        save_judgment(built.store, built.corpus, judge, query_id, doc_id, relevance)


def test_the_second_sample_is_a_fixed_tenth():
    ids = [f"q{index:04d}" for index in range(500)]
    sample = second_sample(ids)
    assert len(sample) == 50
    assert sample == second_sample(reversed(ids))
    assert sample != sorted(ids)[:50]


def test_the_second_sample_rounds_up_so_small_sets_still_get_one():
    assert len(second_sample(["q1", "q2", "q3"])) == 1
    assert second_sample([]) == []


def test_the_second_sample_is_pinned():
    # Worked out by hand from the documented hash: a changed salt would change who judges.
    assert second_sample(f"q{index}" for index in range(10)) == ["q3"]


def test_search_finds_documents_by_word_and_by_start_of_word():
    corpus = Corpus([make_doc("d1", title="Refunds explained"), make_doc("d2", title="Baggage")])
    assert [doc.doc_id for doc in corpus.search("refund")] == ["d1"]


def test_search_ranks_more_matched_words_first_then_titles():
    corpus = Corpus(
        [
            make_doc("a-one-word", text="the refund is here and only that"),
            make_doc("b-in-body", text="refund status is here"),
            make_doc("c-in-title", title="refund status"),
        ]
    )
    assert [doc.doc_id for doc in corpus.search("refund status")] == [
        "c-in-title",
        "b-in-body",
        "a-one-word",
    ]


def test_a_title_match_beats_the_same_word_in_a_body():
    corpus = Corpus([make_doc("a", text="refund"), make_doc("z", title="refund")])
    assert [doc.doc_id for doc in corpus.search("refund")] == ["z", "a"]


def test_search_keeps_devanagari_words_whole():
    corpus = Corpus([make_doc("d1", text="आधार कार्ड की जानकारी यहाँ है")])
    assert [doc.doc_id for doc in corpus.search("आधार")] == ["d1"]


def test_search_with_nothing_to_look_for_finds_nothing():
    assert Corpus([make_doc("d1")]).search("  ?? ") == []


def test_search_stops_at_the_limit():
    corpus = Corpus([make_doc(f"d{index}", title="refund") for index in range(5)])
    assert len(corpus.search("refund", limit=3)) == 3


def test_search_results_show_title_and_text_only(built):
    view = search_view(built.corpus, "Title")[0]
    assert set(view) == {"doc_id", "title", "text", "grade"}


def test_documents_are_withheld_until_judging_opens(tmp_path):
    from hinglish_search.annotate.store import Store
    from test_annotate_support import write_queries

    store = Store(tmp_path / "set")
    docs_path = tmp_path / "docs.jsonl"
    write_jsonl(docs_path, [make_doc("d1")])
    write_queries(store, {"chai": ["mera paisa"]})
    with pytest.raises(StageError, match="not frozen"):
        JudgingDocs(store, docs_path).get()


def test_documents_come_through_once_judging_is_open(built):
    assert "d1" in JudgingDocs(built.store, built.docs_path).get().docs


def test_a_corpus_changed_after_pooling_stops_judging(built):
    write_jsonl(built.docs_path, [make_doc("d1", text="A rebuilt corpus with new wording here.")])
    with pytest.raises(StageError, match="corpus changed after pooling"):
        JudgingDocs(built.store, built.docs_path).get()


def test_a_corpus_changed_mid_session_is_caught_too(built):
    docs = JudgingDocs(built.store, built.docs_path)
    docs.get()
    write_jsonl(built.docs_path, [make_doc("d1", text="A rebuilt corpus with new wording here.")])
    with pytest.raises(StageError, match="corpus changed after pooling"):
        docs.get()


def test_a_missing_corpus_is_a_plain_refusal(built):
    built.docs_path.unlink()
    with pytest.raises(StageError, match="No corpus"):
        JudgingDocs(built.store, built.docs_path).get()


def test_the_queue_shows_one_query_with_title_and_text(built):
    view = next_view(built.store, built.corpus, "anu")
    query = view["query"]
    assert query["query_id"] == Q1
    assert query["text"] == "mera paisa kab aayega"
    assert sorted(doc["doc_id"] for doc in query["docs"]) == ["d1", "d2", "d3"]
    assert all(set(doc) == {"doc_id", "title", "text", "grade"} for doc in query["docs"])
    assert all(doc["grade"] is None for doc in query["docs"])


def test_the_view_says_nothing_of_who_wrote_the_query_or_where_a_document_came_from(built):
    query = next_view(built.store, built.corpus, "anu")["query"]
    assert set(query) == {"query_id", "text", "status", "docs"}
    assert "writer-one" not in str(query)
    assert "source" not in str(query)
    assert "example.gov.in" not in str(query)


def test_documents_appear_in_the_pool_order(built):
    query = next_view(built.store, built.corpus, "anu")["query"]
    assert [doc["doc_id"] for doc in query["docs"]] == built.store.pool()[Q1]


def test_a_judgment_appends_a_row_with_the_judge_including_zero(built):
    save_judgment(built.store, built.corpus, "Anu", Q1, "d1", 0)
    row = built.store.qrels()[0]
    assert (row.query_id, row.doc_id, row.relevance, row.judge) == (Q1, "d1", 0, "anu")


def test_a_query_is_done_once_every_pooled_document_is_judged_and_one_helps(built):
    assert save_judgment(built.store, built.corpus, "anu", Q1, "d1", 0)["status"] == OPEN
    assert save_judgment(built.store, built.corpus, "anu", Q1, "d2", 2)["status"] == OPEN
    assert save_judgment(built.store, built.corpus, "anu", Q1, "d3", 0)["status"] == DONE


def test_partly_helps_is_enough_for_an_answer(built):
    judge_all(built, Q2, {"d3": 0})
    assert save_judgment(built.store, built.corpus, "anu", Q2, "d4", 1)["status"] == DONE


def test_all_zeros_leaves_a_query_needing_a_decision(built):
    judge_all(built, Q2, {"d3": 0})
    assert save_judgment(built.store, built.corpus, "anu", Q2, "d4", 0)["status"] == NEEDS_ANSWER
    assert next_view(built.store, built.corpus, "anu")["query"]["status"] == NEEDS_ANSWER


def test_changing_your_mind_keeps_one_row(built):
    save_judgment(built.store, built.corpus, "anu", Q1, "d1", 0)
    save_judgment(built.store, built.corpus, "anu", Q1, "d2", 1)
    save_judgment(built.store, built.corpus, "anu", Q1, "d1", 2)
    rows = {(row.doc_id, row.relevance) for row in built.store.qrels()}
    assert rows == {("d1", 2), ("d2", 1)}
    assert len(built.store.qrels()) == 2


def test_a_judge_cannot_overwrite_another_judge(built):
    save_judgment(built.store, built.corpus, "anu", Q1, "d1", 2)
    with pytest.raises(Refused, match="anu already judged"):
        save_judgment(built.store, built.corpus, "bala", Q1, "d1", 0)
    assert built.store.qrels()[0].relevance == 2


def test_judging_needs_a_grant(built):
    with pytest.raises(Refused, match="CC BY 4.0"):
        save_judgment(built.store, built.corpus, "stranger", Q1, "d1", 2)
    assert built.store.qrels() == []


def test_an_unknown_document_or_query_is_refused(built):
    with pytest.raises(NotFound):
        save_judgment(built.store, built.corpus, "anu", Q1, "ghost", 2)
    with pytest.raises(NotFound):
        save_judgment(built.store, built.corpus, "anu", "q9999", "d1", 2)


def test_a_document_found_by_search_can_be_judged_and_stays_with_the_query(tmp_path):
    docs = [make_doc("d1"), make_doc("missed", title="The real answer")]
    built = judging_set(tmp_path, {"mera paisa": ["d1"]}, docs=docs)
    assert search_view(built.corpus, "real answer")[0]["doc_id"] == "missed"

    save_judgment(built.store, built.corpus, "anu", Q1, "missed", 2)
    save_judgment(built.store, built.corpus, "anu", Q1, "d1", 0)

    assert validate_testset(built.store.queries(), built.store.qrels(), docs) == []
    view = query_view(built.store, built.corpus, "anu", Q1)["query"]
    assert [(doc["doc_id"], doc["grade"]) for doc in view["docs"]] == [("d1", 0), ("missed", 2)]


def test_the_queue_finishes_a_judges_own_work_first(built):
    judge_all(built, Q2, {"d3": 0}, judge="bala")
    assert next_view(built.store, built.corpus, "bala")["query"]["query_id"] == Q2
    assert next_view(built.store, built.corpus, "anu")["query"]["query_id"] == Q1


def test_the_queue_prefers_untouched_queries_then_picks_up_abandoned_ones(built):
    judge_all(built, Q1, {"d1": 0}, judge="bala")
    assert next_view(built.store, built.corpus, "anu")["query"]["query_id"] == Q2
    judge_all(built, Q2, {"d3": 2, "d4": 0}, judge="anu")
    assert next_view(built.store, built.corpus, "anu")["query"]["query_id"] == Q1


def test_the_queue_ends(built):
    judge_all(built, Q1, {"d1": 2, "d2": 0, "d3": 0})
    judge_all(built, Q2, {"d3": 2, "d4": 0})
    view = next_view(built.store, built.corpus, "anu")
    assert view["query"] is None
    assert view["counts"] == {"total": 2, "done": 2}


def test_stepping_back_shows_earlier_grades(built):
    judge_all(built, Q2, {"d3": 1})
    view = query_view(built.store, built.corpus, "anu", Q2)["query"]
    assert {doc["doc_id"]: doc["grade"] for doc in view["docs"]} == {"d3": 1, "d4": None}


def test_no_answer_waits_until_every_pooled_document_is_checked(built):
    judge_all(built, Q2, {"d3": 0})
    with pytest.raises(Refused, match="Judge every document"):
        mark_no_answer(built.store, "anu", Q2)
    assert built.store.no_answer() == []


def test_no_answer_is_refused_once_a_document_helps(built):
    judge_all(built, Q2, {"d3": 1, "d4": 0})
    with pytest.raises(Refused, match="has an answer"):
        mark_no_answer(built.store, "anu", Q2)
    assert built.store.no_answer() == []


def test_no_answer_moves_the_query_and_its_zeros_and_keeps_the_fingerprint(built):
    store = built.store
    before = query_text_fingerprint(store.written())
    judge_all(built, Q2, {"d3": 0, "d4": 0})
    judge_all(built, Q1, {"d1": 2})

    mark_no_answer(store, "anu", Q2)

    assert [query.query_id for query in store.no_answer()] == [Q2]
    assert [query.query_id for query in store.queries()] == [Q1]
    assert {row.query_id for row in store.qrels()} == {Q1}
    assert sorted(row.doc_id for row in store.no_answer_qrels()) == ["d3", "d4"]
    assert query_text_fingerprint(store.written()) == before
    store.require_frozen_queries()


def test_the_rows_move_as_query_rows_the_freeze_can_read(built):
    judge_all(built, Q2, {"d3": 0, "d4": 0})
    mark_no_answer(built.store, "anu", Q2)
    assert '"provenance": "human"' in built.store.path(NO_ANSWER_NAME).read_text(encoding="utf-8")


def test_a_no_answer_query_leaves_the_queue(built):
    judge_all(built, Q2, {"d3": 0, "d4": 0})
    mark_no_answer(built.store, "anu", Q2)
    judge_all(built, Q1, {"d1": 2, "d2": 0, "d3": 0})
    view = next_view(built.store, built.corpus, "anu")
    assert view["query"] is None
    assert view["counts"] == {"total": 2, "done": 2}
    with pytest.raises(NotFound):
        save_judgment(built.store, built.corpus, "anu", Q2, "d3", 2)


def test_restore_undoes_no_answer_exactly(built):
    store = built.store
    judge_all(built, Q2, {"d3": 0, "d4": 0})
    rows_before = sorted(row.doc_id for row in store.qrels())
    mark_no_answer(store, "anu", Q2)

    restore_query(store, Q2)

    assert store.no_answer() == []
    assert store.no_answer_qrels() == []
    assert {query.query_id for query in store.queries()} == {Q1, Q2}
    assert sorted(row.doc_id for row in store.qrels()) == rows_before
    store.require_frozen_queries()
    assert next_view(store, built.corpus, "anu")["query"]["query_id"] == Q2


def test_restoring_a_query_that_was_not_moved_is_refused(built):
    with pytest.raises(NotFound):
        restore_query(built.store, Q1)


def test_second_judge_rows_stay_out_of_the_main_file(built):
    query_id = second_sample(built.store.pool())[0]
    doc_id = built.store.pool()[query_id][0]
    save_judgment(built.store, built.corpus, "bala", query_id, doc_id, 1, mode="second")
    assert built.store.qrels() == []
    assert [row.judge for row in built.store.second_qrels()] == ["bala"]


def test_both_judges_on_one_document_still_pass_the_freeze_checks(built):
    query_id = second_sample(built.store.pool())[0]
    doc_id = built.store.pool()[query_id][0]
    save_judgment(built.store, built.corpus, "anu", query_id, doc_id, 2)
    save_judgment(built.store, built.corpus, "bala", query_id, doc_id, 0, mode="second")
    pairs = [(row.query_id, row.doc_id) for row in built.store.qrels()]
    assert len(pairs) == len(set(pairs))


def test_the_second_judge_never_sees_the_first_judges_work(tmp_path):
    docs = [make_doc("d1"), make_doc("d2"), make_doc("found-by-search")]
    built = judging_set(tmp_path, {"mera paisa": ["d1", "d2"]}, docs=docs)
    save_judgment(built.store, built.corpus, "anu", Q1, "d1", 2)
    save_judgment(built.store, built.corpus, "anu", Q1, "found-by-search", 2)

    view = query_view(built.store, built.corpus, "bala", Q1, mode="second")["query"]

    assert sorted(doc["doc_id"] for doc in view["docs"]) == ["d1", "d2"]
    assert all(doc["grade"] is None for doc in view["docs"])
    assert view["status"] is None


def test_the_second_judge_sees_their_own_grades(built):
    query_id = second_sample(built.store.pool())[0]
    doc_id = built.store.pool()[query_id][0]
    save_judgment(built.store, built.corpus, "bala", query_id, doc_id, 1, mode="second")
    view = query_view(built.store, built.corpus, "bala", query_id, mode="second")["query"]
    assert {doc["doc_id"]: doc["grade"] for doc in view["docs"]}[doc_id] == 1


def test_the_second_pass_is_limited_to_the_sample(tmp_path):
    pool = {f"sawal number {index}": [f"d{index}"] for index in range(20)}
    built = judging_set(tmp_path, pool)
    outside = (set(built.store.pool()) - set(second_sample(built.store.pool()))).pop()
    with pytest.raises(NotFound, match="not in the second judge's sample"):
        save_judgment(
            built.store, built.corpus, "bala", outside, built.store.pool()[outside][0], 1, "second"
        )


def test_the_second_pass_is_limited_to_pooled_documents(tmp_path):
    docs = [make_doc("d1"), make_doc("elsewhere")]
    built = judging_set(tmp_path, {"mera paisa": ["d1"]}, docs=docs)
    with pytest.raises(Refused, match="pooled documents only"):
        save_judgment(built.store, built.corpus, "bala", Q1, "elsewhere", 1, mode="second")


def test_one_person_cannot_judge_a_query_in_both_passes(tmp_path):
    built = judging_set(tmp_path, {"mera paisa": ["d1", "d2"]})
    save_judgment(built.store, built.corpus, "anu", Q1, "d1", 2)
    with pytest.raises(Refused, match="different person"):
        save_judgment(built.store, built.corpus, "anu", Q1, "d2", 2, mode="second")
    save_judgment(built.store, built.corpus, "bala", Q1, "d2", 2, mode="second")
    with pytest.raises(Refused, match="different person"):
        save_judgment(built.store, built.corpus, "bala", Q1, "d2", 2)


def test_the_second_queue_skips_a_judges_own_queries(tmp_path):
    built = judging_set(tmp_path, {"mera paisa": ["d1"]})
    save_judgment(built.store, built.corpus, "anu", Q1, "d1", 2)
    assert next_view(built.store, built.corpus, "anu", "second")["query"] is None
    assert next_view(built.store, built.corpus, "bala", "second")["query"]["query_id"] == Q1


def test_the_first_queue_skips_queries_a_judge_second_judged(tmp_path):
    built = judging_set(tmp_path, {"mera paisa": ["d1", "d2"]})
    save_judgment(built.store, built.corpus, "bala", Q1, "d1", 2, mode="second")
    assert next_view(built.store, built.corpus, "bala")["query"] is None


def test_the_second_queue_ends_and_counts_the_sample(tmp_path):
    built = judging_set(tmp_path, {"mera paisa": ["d1"]})
    assert next_view(built.store, built.corpus, "bala", "second")["counts"] == {
        "total": 1,
        "done": 0,
    }
    save_judgment(built.store, built.corpus, "bala", Q1, "d1", 1, mode="second")
    view = next_view(built.store, built.corpus, "bala", "second")
    assert view["query"] is None
    assert view["counts"] == {"total": 1, "done": 1}


def test_a_no_answer_query_stays_in_the_second_sample(tmp_path):
    built = judging_set(tmp_path, {"mera paisa": ["d1"]})
    save_judgment(built.store, built.corpus, "anu", Q1, "d1", 0)
    mark_no_answer(built.store, "anu", Q1)
    view = next_view(built.store, built.corpus, "bala", "second")
    assert view["query"]["query_id"] == Q1
    save_judgment(built.store, built.corpus, "bala", Q1, "d1", 0, mode="second")
    assert len(built.store.second_qrels()) == 1


def test_a_second_judge_of_a_no_answer_query_is_still_kept_apart(tmp_path):
    built = judging_set(tmp_path, {"mera paisa": ["d1"]})
    save_judgment(built.store, built.corpus, "anu", Q1, "d1", 0)
    mark_no_answer(built.store, "anu", Q1)
    with pytest.raises(Refused, match="different person"):
        save_judgment(built.store, built.corpus, "anu", Q1, "d1", 0, mode="second")


def test_nothing_can_be_judged_after_the_judgments_freeze(built):
    import json

    manifest = built.store.manifest() | {"stage": JUDGMENTS_FROZEN}
    built.store.path(MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    for change in (
        lambda: save_judgment(built.store, built.corpus, "anu", Q1, "d1", 2),
        lambda: mark_no_answer(built.store, "anu", Q1),
        lambda: restore_query(built.store, Q1),
    ):
        with pytest.raises(StageError, match="frozen"):
            change()
    assert built.store.qrels() == []


def test_judging_progress_counts_every_state(built):
    judge_all(built, Q1, {"d1": 2})
    judge_all(built, Q2, {"d3": 0, "d4": 0})
    progress = judging_progress(built.store)
    assert progress["pooled_pairs"] == 5
    assert progress["judged_pairs"] == 3
    assert progress["queries_open"] == 1
    assert progress["queries_need_answer"] == 1
    assert progress["queries_done"] == 0


def test_a_document_found_by_search_never_pushes_progress_past_the_pool(tmp_path):
    docs = [make_doc("d1"), make_doc("missed")]
    built = judging_set(tmp_path, {"mera paisa": ["d1"]}, docs=docs)
    judge_all(built, Q1, {"d1": 0, "missed": 2})
    progress = judging_progress(built.store)
    assert (progress["judged_pairs"], progress["pooled_pairs"]) == (1, 1)
    assert progress["found_by_search"] == 1


def test_judging_progress_keeps_counting_moved_zeros(built):
    judge_all(built, Q2, {"d3": 0, "d4": 0})
    mark_no_answer(built.store, "anu", Q2)
    assert judging_progress(built.store)["judged_pairs"] == 2


def test_a_whole_set_judged_here_passes_the_real_freeze_and_loads(tmp_path):
    docs = [
        make_doc("d1", split="heldout"),
        make_doc("d2"),
        make_doc("d3"),
        make_doc("d4"),
    ]
    built = judging_set(tmp_path, POOL, docs=docs)
    write_jsonl(built.store.path("docs.jsonl"), docs)
    judge_all(built, Q1, {"d1": 2, "d2": 1, "d3": 0})
    judge_all(built, Q2, {"d3": 0, "d4": 0})
    mark_no_answer(built.store, "anu", Q2)
    second = second_sample(built.store.pool())[0]
    for doc_id in built.store.pool()[second]:
        save_judgment(built.store, built.corpus, "bala", second, doc_id, 1, mode="second")

    manifest = freeze_judgments(built.store.directory, built.docs_path)
    assert manifest["n_no_answer"] == 1
    assert manifest["stage"] == JUDGMENTS_FROZEN

    loaded = load_query_set(built.store.directory)
    assert [query.query_id for query in loaded.queries] == [Q1]
    assert [query.query_id for query in loaded.no_answer] == [Q2]
    assert loaded.judgments[Q1] == {"d1": 2, "d2": 1, "d3": 0}


def test_side_files_never_change_what_the_scored_files_hold(built):
    judge_all(built, Q2, {"d3": 0, "d4": 0})
    mark_no_answer(built.store, "anu", Q2)
    assert "q0002" not in built.store.path(QRELS_NAME).read_text(encoding="utf-8")
    assert "q0002" not in built.store.path(QUERIES_NAME).read_text(encoding="utf-8")
    assert "q0002" in built.store.path(NO_ANSWER_QRELS_NAME).read_text(encoding="utf-8")


def test_doc_views_match_the_shared_text_rule(built):
    doc = built.corpus.docs["d1"]
    view = next(
        item
        for item in next_view(built.store, built.corpus, "anu")["query"]["docs"]
        if item["doc_id"] == "d1"
    )
    assert f"{view['title']}\n{view['text']}" == doc_to_text(doc)
