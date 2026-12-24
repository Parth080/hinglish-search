import shutil
from pathlib import Path

import pytest

from hinglish_search.eval import querysets
from hinglish_search.eval.querysets import load_query_set
from hinglish_search.testset import NO_ANSWER_NAME, QRELS_NAME, QUERIES_NAME

TINY = Path(__file__).parent / "fixtures" / "eval" / "tiny"


def copy_of_tiny(tmp_path: Path) -> Path:
    target = tmp_path / "copy"
    shutil.copytree(TINY, target)
    return target


def append_line(path: Path, line: str) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def test_loads_every_part_of_a_set() -> None:
    query_set = load_query_set(TINY)
    assert query_set.name == "tiny"
    assert query_set.path == TINY
    assert len(query_set.queries) == 8
    assert len(query_set.docs) == 12
    assert query_set.split is None
    assert query_set.docs_path == TINY / "docs.jsonl"


def test_judgments_map_query_to_doc_to_relevance_and_keep_zeros() -> None:
    judgments = load_query_set(TINY).judgments
    assert judgments["q1"] == {"tax-refund-en": 2, "air-refund-en": 0}
    assert judgments["q6"] == {"griev-status-hi": 2, "griev-file-hi": 1}


def test_doc_groups_fall_back_to_the_doc_id() -> None:
    query_set = load_query_set(TINY)
    assert query_set.doc_groups["tax-refund-hi"] == "tax-refund"
    query_set.docs[0].group_id = None
    assert query_set.doc_groups[query_set.docs[0].doc_id] == query_set.docs[0].doc_id


def test_qrels_round_trip_from_judgments() -> None:
    query_set = load_query_set(TINY, split="dev")
    rows = {(row.query_id, row.doc_id, row.relevance) for row in query_set.qrels}
    assert rows == {("q7", "air-delay-en", 2), ("q8", "griev-file-en", 2)}


@pytest.mark.parametrize(("split", "count"), [("dev", 2), ("test", 6)])
def test_split_filter_keeps_only_that_split(split: str, count: int) -> None:
    query_set = load_query_set(TINY, split=split)
    assert query_set.split == split
    assert len(query_set.queries) == count
    assert {query.split for query in query_set.queries} == {split}


def test_split_filter_also_filters_judgments() -> None:
    query_set = load_query_set(TINY, split="dev")
    assert set(query_set.judgments) == {"q7", "q8"}


def test_split_filter_keeps_all_documents() -> None:
    assert len(load_query_set(TINY, split="dev").docs) == 12


def test_a_split_goes_in_the_name_so_results_never_collide() -> None:
    assert load_query_set(TINY, split="dev").name == "tiny-dev"
    assert load_query_set(TINY, split="test").name == "tiny-test"


def test_an_empty_split_is_an_error_not_a_silent_zero(tmp_path: Path) -> None:
    folder = copy_of_tiny(tmp_path)
    text = (folder / QUERIES_NAME).read_text(encoding="utf-8")
    (folder / QUERIES_NAME).write_text(text.replace('"split": "dev"', '"split": "test"'), "utf-8")
    with pytest.raises(ValueError, match="no dev queries"):
        load_query_set(folder, split="dev")


def test_no_answer_queries_load_and_follow_the_split() -> None:
    assert [q.query_id for q in load_query_set(TINY).no_answer] == ["na1", "na2", "na3", "na4"]
    # na4 is marked dev. The others carry no split, so they join either side.
    assert [q.query_id for q in load_query_set(TINY, split="test").no_answer] == [
        "na1",
        "na2",
        "na3",
    ]
    assert len(load_query_set(TINY, split="dev").no_answer) == 4


def test_a_set_without_a_no_answer_file_has_none(tmp_path: Path) -> None:
    folder = copy_of_tiny(tmp_path)
    (folder / NO_ANSWER_NAME).unlink()
    assert load_query_set(folder).no_answer == []


def test_a_set_without_docs_uses_the_main_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = copy_of_tiny(tmp_path)
    corpus = tmp_path / "main_corpus.jsonl"
    (folder / "docs.jsonl").rename(corpus)
    monkeypatch.setattr(querysets, "DOCS_PATH", corpus)
    query_set = load_query_set(folder)
    assert query_set.docs_path == corpus
    assert len(query_set.docs) == 12


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ('{"query_id": "q1", "doc_id": "missing", "relevance": 2}', "unknown document"),
        ('{"query_id": "gone", "doc_id": "tax-pan-en", "relevance": 2}', "unknown query"),
        ('{"query_id": "q1", "doc_id": "tax-refund-en", "relevance": 2}', "duplicate judgment"),
    ],
)
def test_broken_judgments_fail_the_load(tmp_path: Path, line: str, problem: str) -> None:
    folder = copy_of_tiny(tmp_path)
    append_line(folder / QRELS_NAME, line)
    with pytest.raises(ValueError, match=problem):
        load_query_set(folder)


def test_a_query_with_no_answer_fails_rather_than_vanish_from_the_average(tmp_path: Path) -> None:
    folder = copy_of_tiny(tmp_path)
    append_line(
        folder / QUERIES_NAME,
        '{"query_id": "q9", "text": "unjudged query", "provenance": "llm-pilot", "split": "test"}',
    )
    with pytest.raises(ValueError, match="no answering document"):
        load_query_set(folder, split="test")
