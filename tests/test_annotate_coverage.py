import json

import pytest

from hinglish_search.annotate.coverage import (
    MEDIQ_TOKENS_PATH,
    MIXED_SCRIPT_TARGET,
    NO_ANSWER_TARGET,
    TOKEN_PAIRS,
    build_report,
    format_report,
    token_table,
)
from hinglish_search.annotate.judging import mark_no_answer, save_judgment
from hinglish_search.annotate.store import Store
from hinglish_search.annotate.topics import TOPICS
from hinglish_search.schema import Query, write_jsonl
from hinglish_search.testset import (
    MAX_WRITER_SHARE,
    MIN_HELDOUT_TEST_QUERIES,
    MIN_WRITERS,
    assign_query_splits,
)
from test_annotate_support import judging_set, make_doc, write_queries

NO_REFERENCE = "does-not-exist.json"


def query(text: str) -> Query:
    return Query(query_id=text, text=text, provenance="human", author="chai")


def report_for(store: Store, tmp_path, docs=None, reference=None) -> dict:
    docs_path = tmp_path / "docs.jsonl"
    if docs is not None:
        write_jsonl(docs_path, docs)
    return build_report(store, docs_path, reference or tmp_path / NO_REFERENCE)


def reference_file(tmp_path, forms: dict[str, int]):
    """A reference table in the same shape as the real data/external file."""
    path = tmp_path / "mediq_tokens.json"
    table = {"source": {"name": "MEDIQ v0.6.0"}, "texts": 10, "tokens": 90, "forms": forms}
    path.write_text(json.dumps(table), encoding="utf-8")
    return path


def test_the_report_runs_on_an_empty_folder(tmp_path):
    report = report_for(Store(tmp_path / "empty"), tmp_path)
    assert report["written"] == 0
    assert report["heldout"] is None
    assert "Stage: writing" in format_report(report)


def test_writers_and_shares_are_reported(tmp_path):
    store = Store(tmp_path)
    write_queries(store, {"chai": ["ek", "do", "teen"], "bala": ["char"]})
    writers = report_for(store, tmp_path)["writers"]
    assert writers["counts"] == {"chai": 3, "bala": 1}
    assert writers["shares"]["chai"] == pytest.approx(0.75)
    assert writers["min_writers"] == MIN_WRITERS
    assert writers["max_share"] == MAX_WRITER_SHARE


def test_too_few_writers_misses_the_target(tmp_path):
    store = Store(tmp_path)
    write_queries(store, {"a1": ["ek"], "b1": ["do"]})
    assert report_for(store, tmp_path)["writers"]["met"] is False


def test_one_dominant_writer_misses_the_target_even_with_enough_writers(tmp_path):
    store = Store(tmp_path)
    write_queries(store, {"a1": ["ek", "do", "teen", "char"], "b1": ["panch"], "c1": ["chhe"]})
    assert report_for(store, tmp_path)["writers"]["met"] is False


def test_three_balanced_writers_meet_the_target(tmp_path):
    store = Store(tmp_path)
    write_queries(store, {"a1": ["ek"], "b1": ["do"], "c1": ["teen"]})
    assert report_for(store, tmp_path)["writers"]["met"] is True


def test_exactly_the_maximum_share_is_allowed_as_the_gate_allows_it(tmp_path):
    store = Store(tmp_path)
    write_queries(store, {"a1": ["ek", "do", "teen"], "b1": ["char"], "c1": ["panch"]})
    assert report_for(store, tmp_path)["writers"]["shares"]["a1"] == MAX_WRITER_SHARE
    assert report_for(store, tmp_path)["writers"]["met"] is True


def test_writer_shares_follow_the_gate_and_leave_out_no_answer_queries(tmp_path):
    built = judging_set(tmp_path, {"mera paisa": ["d1"], "paisa wapas": ["d2"]})
    store = built.store
    moved = store.queries()[0]
    save_judgment(store, built.corpus, "anu", moved.query_id, "d1", 0)
    mark_no_answer(store, "anu", moved.query_id)

    report = build_report(store, built.docs_path, tmp_path / NO_REFERENCE)
    assert report["writers"]["counts"] == {"writer-one": 1}
    assert report["written"] == 2


def test_writers_without_a_grant_are_flagged(tmp_path):
    store = Store(tmp_path)
    store.append("queries.jsonl", query("mera paisa"))
    report = report_for(store, tmp_path)
    assert report["writers_without_grant"] == ["chai"]
    assert "No CC BY 4.0 grant from: chai" in format_report(report)


def test_tags_are_counted(tmp_path):
    store = Store(tmp_path)
    write_queries(store, {"chai": ["paisa", "mera paisa kab aayega", "refund"]})
    tags = report_for(store, tmp_path)["tags"]
    assert tags["short"] == 2
    assert tags["typo"] == 0


def test_domains_show_the_prompts_lean_and_the_answers_home(tmp_path):
    domains_docs = [make_doc("d1", domain="tax"), make_doc("d2", domain="air_travel")]
    built = judging_set(tmp_path, {"mera paisa": ["d1", "d2"]}, docs=domains_docs)
    store = built.store
    query_id = store.queries()[0].query_id
    save_judgment(store, built.corpus, "anu", query_id, "d1", 2)
    save_judgment(store, built.corpus, "anu", query_id, "d2", 0)

    domains = build_report(store, built.docs_path, tmp_path / NO_REFERENCE)["domains"]
    assert domains["by_prompt"] == {"no area": 1}
    assert domains["by_answer"] == {"tax": 1}


def test_a_query_with_answers_in_two_domains_counts_once_in_each(tmp_path):
    domains_docs = [make_doc("d1", domain="tax"), make_doc("d2", domain="air_travel")]
    built = judging_set(tmp_path, {"mera paisa": ["d1", "d2"]}, docs=domains_docs)
    query_id = built.store.queries()[0].query_id
    save_judgment(built.store, built.corpus, "anu", query_id, "d1", 2)
    save_judgment(built.store, built.corpus, "anu", query_id, "d2", 1)
    domains = build_report(built.store, built.docs_path, tmp_path / NO_REFERENCE)["domains"]
    assert domains["by_answer"] == {"air_travel": 1, "tax": 1}


def test_a_topics_domain_reaches_the_prompt_table(tmp_path):
    from hinglish_search.annotate.writing import add_query, sign_in

    store = Store(tmp_path)
    sign_in(store, "chai", grant=True)
    topic = next(item for item in TOPICS if item.domain == "banking")
    add_query(store, "chai", "mera paisa", topic_id=topic.topic_id)
    assert report_for(store, tmp_path)["domains"]["by_prompt"] == {"banking": 1}


def heldout_set(tmp_path, count: int):
    """A judged set of ``count`` queries, each answered on its own held-out document."""
    pool = {f"sawal number {index}": [f"d{index}"] for index in range(count)}
    docs = [make_doc(f"d{index}", split="heldout") for index in range(count)]
    built = judging_set(tmp_path, pool, docs=docs)
    for row in built.store.queries():
        doc_id = built.store.pool()[row.query_id][0]
        save_judgment(built.store, built.corpus, "anu", row.query_id, doc_id, 2)
    return built


def test_heldout_reach_is_projected_before_splits_exist(tmp_path):
    built = heldout_set(tmp_path, 40)
    store = built.store
    heldout = build_report(store, built.docs_path, tmp_path / NO_REFERENCE)["heldout"]

    assert heldout["projected"] is True
    assert heldout["target"] == MIN_HELDOUT_TEST_QUERIES
    groups = {f"d{index}": f"d{index}" for index in range(40)}
    assigned = assign_query_splits(store.queries(), store.qrels(), groups)
    expected = sum(query.split == "test" for query in assigned)
    assert 0 < expected < 40
    assert heldout["reaching"] == expected
    assert heldout["test_queries"] == expected
    assert heldout["met"] is False


def test_heldout_reach_uses_the_real_splits_once_they_exist(tmp_path):
    from hinglish_search.testset import freeze_judgments

    built = heldout_set(tmp_path, 40)
    manifest = freeze_judgments(built.store.directory, built.docs_path)
    heldout = build_report(built.store, built.docs_path, tmp_path / NO_REFERENCE)["heldout"]
    assert heldout["projected"] is False
    assert heldout["reaching"] == manifest["n_test"]
    assert all(query.split for query in built.store.queries())


def test_answers_on_training_documents_do_not_reach_held_out(tmp_path):
    built = judging_set(tmp_path, {"mera paisa": ["d1"]}, docs=[make_doc("d1", split="train")])
    query_id = built.store.queries()[0].query_id
    save_judgment(built.store, built.corpus, "anu", query_id, "d1", 2)
    heldout = build_report(built.store, built.docs_path, tmp_path / NO_REFERENCE)["heldout"]
    assert heldout["reaching"] == 0


def test_a_zero_on_a_held_out_document_reaches_nothing(tmp_path):
    built = judging_set(tmp_path, {"mera paisa": ["d1"]}, docs=[make_doc("d1", split="heldout")])
    query_id = built.store.queries()[0].query_id
    save_judgment(built.store, built.corpus, "anu", query_id, "d1", 0)
    heldout = build_report(built.store, built.docs_path, tmp_path / NO_REFERENCE)["heldout"]
    assert heldout["reaching"] == 0


def test_mixed_script_is_measured_against_about_five_percent(tmp_path):
    store = Store(tmp_path)
    rows = [f"sawal number {index}" for index in range(19)] + ["mera आधार update"]
    write_queries(store, {"chai": rows})
    mixed = report_for(store, tmp_path)["mixed_script"]
    assert mixed["count"] == 1
    assert mixed["share"] == pytest.approx(0.05)
    assert mixed["target"] == MIXED_SCRIPT_TARGET
    assert mixed["met"] is True


@pytest.mark.parametrize("mixed_rows, met", [(1, False), (2, True), (3, True), (4, False)])
def test_mixed_script_has_a_band_around_the_target(tmp_path, mixed_rows, met):
    store = Store(tmp_path)
    rows = [f"mera आधार update {index}" for index in range(mixed_rows)]
    rows += [f"sawal number {index}" for index in range(50 - mixed_rows)]
    write_queries(store, {"chai": rows})
    assert report_for(store, tmp_path)["mixed_script"]["met"] is met


def test_no_answer_queries_count_toward_their_own_target(tmp_path):
    built = judging_set(tmp_path, {"mera paisa": ["d1"]})
    query_id = built.store.queries()[0].query_id
    save_judgment(built.store, built.corpus, "anu", query_id, "d1", 0)
    mark_no_answer(built.store, "anu", query_id)
    report = build_report(built.store, built.docs_path, tmp_path / NO_REFERENCE)
    assert report["no_answer"] == {"count": 1, "target": NO_ANSWER_TARGET}
    assert report["written"] == 1


def test_judging_progress_is_part_of_the_report(tmp_path):
    built = judging_set(tmp_path, {"mera paisa": ["d1", "d2"]})
    query_id = built.store.queries()[0].query_id
    save_judgment(built.store, built.corpus, "anu", query_id, "d1", 2)
    report = build_report(built.store, built.docs_path, tmp_path / NO_REFERENCE)
    assert report["judging"]["pooled_pairs"] == 2
    assert report["judging"]["judged_pairs"] == 1
    assert "Judged: 1 of 2 pooled pairs, plus 0 found by search" in format_report(report)


def test_the_pairs_named_in_the_plan_are_all_compared():
    assert {("nhi", "nahi"), ("h", "hai"), ("kb", "kab"), ("kre", "kare")} <= set(TOKEN_PAIRS)


def test_token_counts_ignore_case_and_whole_words_only():
    rows = {
        row["short"]: row
        for row in token_table(
            [query("Nhi hua"), query("nahi hai"), query("nhi h"), query("hai")], None
        )
    }
    assert (rows["nhi"]["short_count"], rows["nhi"]["full_count"]) == (2, 1)
    assert rows["nhi"]["short_share"] == pytest.approx(2 / 3)
    assert (rows["h"]["short_count"], rows["h"]["full_count"]) == (1, 2)


def test_a_pair_nobody_typed_has_no_share():
    row = token_table([query("mera paisa")], None)[0]
    assert row["short_share"] is None


def test_the_reference_table_is_compared_in_its_real_shape(tmp_path):
    store = Store(tmp_path)
    write_queries(store, {"chai": ["kaam nhi hua", "kaam nahi hua hai"]})
    reference = reference_file(tmp_path, {"nhi": 504, "nahi": 243, "h": 1509, "hai": 3668})
    report = report_for(store, tmp_path, reference=reference)

    row = next(item for item in report["tokens"] if item["short"] == "nhi")
    assert row["short_share"] == pytest.approx(0.5)
    assert row["reference_short_share"] == pytest.approx(504 / 747)
    assert report["reference"] == "MEDIQ v0.6.0"
    assert "against MEDIQ v0.6.0" in format_report(report)


def test_the_real_reference_table_loads_if_it_is_here():
    if not MEDIQ_TOKENS_PATH.exists():
        pytest.skip("no data/external/mediq_tokens.json on this machine")
    table = json.loads(MEDIQ_TOKENS_PATH.read_text(encoding="utf-8"))
    rows = token_table([], table["forms"])
    nhi = next(row for row in rows if row["short"] == "nhi")
    assert nhi["reference_short_share"] == pytest.approx(504 / 747)
    assert all(row["reference_short_share"] is not None for row in rows)


def test_a_missing_reference_is_skipped_plainly(tmp_path):
    store = Store(tmp_path)
    write_queries(store, {"chai": ["kaam nhi hua"]})
    report = report_for(store, tmp_path)
    assert report["reference"] is None
    assert all(row["reference_short_share"] is None for row in report["tokens"])
    assert "no reference table found" in format_report(report)


def test_a_prompt_echoing_the_corpus_is_reported(tmp_path):
    phrase = TOPICS[0].prompt
    report = report_for(Store(tmp_path), tmp_path, docs=[make_doc("d1", text=f"About {phrase}.")])
    assert report["prompt_echoes"]
    assert f"Prompt {TOPICS[0].topic_id} repeats corpus wording" in format_report(report)


def test_the_text_report_reads_as_words_not_python(tmp_path):
    store = Store(tmp_path)
    write_queries(store, {"chai": ["mera paisa"]})
    text = format_report(report_for(store, tmp_path))
    assert "Area of the prompt: no area 1" in text
    assert "Domain of the answers: none yet" in text


def test_the_gate_verdict_is_included(tmp_path):
    store = Store(tmp_path)
    write_queries(store, {"chai": ["mera paisa"]})
    report = report_for(store, tmp_path)
    assert report["gate"]["publishable"] is False
    assert "Gate: not publishable yet" in format_report(report)


def test_the_text_report_shows_targets_for_the_held_out_count(tmp_path):
    built = heldout_set(tmp_path, 3)
    text = format_report(build_report(built.store, built.docs_path, tmp_path / NO_REFERENCE))
    assert f"need {MIN_HELDOUT_TEST_QUERIES}" in text
    assert "projected" in text


def test_the_report_turns_into_json(tmp_path):
    built = heldout_set(tmp_path, 3)
    report = build_report(built.store, built.docs_path, tmp_path / NO_REFERENCE)
    assert json.loads(json.dumps(report))["written"] == 3
