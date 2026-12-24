"""The three rules that keep training data honest, and what prepare writes."""

from __future__ import annotations

import random

import pytest

from hinglish_search.eval.retrievers import Retriever
from hinglish_search.eval.specs import API_KINDS, get_spec, load_specs
from hinglish_search.schema import doc_to_text, read_jsonl, write_jsonl
from hinglish_search.train import prepare as prepare_module
from hinglish_search.train.config import load_train_config
from hinglish_search.train.prepare import (
    TrainRow,
    build_rows,
    check_rows,
    fuse_rankings,
    pick_negatives,
    prepare,
    require_open_weight,
)
from test_train_support import make_doc, make_query, tiny_config

OPEN_SPEC = {"name": "open", "kind": "dense", "open_weight": True}
CLOSED_SPEC = {"name": "closed", "kind": "openai", "open_weight": False}


class FixedRanking(Retriever):
    """Ranks the same documents for every query, and remembers what it indexed."""

    name = "fixed"

    def __init__(self, ranking: list[str]) -> None:
        self.ranking = ranking
        self.indexed: list[str] = []

    def index(self, docs) -> None:
        self.indexed = [doc.doc_id for doc in docs]

    def search(self, queries, k) -> list[list[str]]:
        return [self.ranking[:k] for _ in queries]


@pytest.fixture
def use_ranking(monkeypatch):
    """Make every miner rank the given documents. Returns the fake retriever."""

    def install(*doc_ids: str) -> FixedRanking:
        retriever = FixedRanking(list(doc_ids))
        monkeypatch.setattr(prepare_module, "build_retriever", lambda spec: retriever)
        return retriever

    return install


@pytest.fixture
def no_miner_may_run(monkeypatch):
    """Mining can take minutes, so a bad row must be refused before it starts."""

    def fail(spec):
        raise AssertionError(f"{spec['name']} was built")

    monkeypatch.setattr(prepare_module, "build_retriever", fail)


def build(queries, docs, miners=(OPEN_SPEC,), per_query=1, depth=10, seed=13):
    return build_rows(queries, docs, list(miners), per_query, depth, seed)


def test_anchor_is_the_query_and_positive_is_the_document_text(use_ranking):
    docs = [make_doc("a", "refund takes four weeks"), make_doc("b", "pan card reissue")]
    use_ranking("b")
    rows, _ = build([make_query("refund kab aayega", "a")], docs)
    assert rows[0].anchor == "refund kab aayega"
    assert rows[0].positive == doc_to_text(docs[0])
    assert rows[0].negatives == [doc_to_text(docs[1])]


# Rule one: only BM25 and open-weight models may rank.


def test_a_spec_with_open_weight_false_is_refused():
    with pytest.raises(ValueError, match="not open-weight"):
        require_open_weight(CLOSED_SPEC)


@pytest.mark.parametrize("flag", [None, "true", 1])
def test_only_a_real_true_counts_as_open(flag):
    with pytest.raises(ValueError, match="not open-weight"):
        require_open_weight({"name": "odd", "kind": "dense", "open_weight": flag})


def test_a_spec_that_does_not_say_is_refused():
    with pytest.raises(ValueError, match="not open-weight"):
        require_open_weight({"name": "unknown", "kind": "bm25"})


@pytest.mark.parametrize("kind", ["openai", "google"])
def test_an_api_kind_is_refused_even_if_marked_open(kind):
    with pytest.raises(ValueError, match="not open-weight"):
        require_open_weight({"name": "api", "kind": kind, "open_weight": True})


def test_every_api_model_in_the_project_is_refused_and_bm25_passes():
    specs = load_specs()
    closed = [spec for spec in specs if spec["kind"] in API_KINDS]
    assert closed
    for spec in closed:
        with pytest.raises(ValueError, match="not open-weight"):
            require_open_weight(spec)
    require_open_weight(get_spec("bm25-char"))
    require_open_weight(get_spec("embeddinggemma-2"))


def test_the_shipped_miners_are_real_open_specs():
    for name in load_train_config().hard_negatives.miners:
        require_open_weight(get_spec(name))


def test_one_closed_miner_stops_the_build_before_any_retriever_exists(no_miner_may_run):
    docs = [make_doc("a", "one"), make_doc("b", "two")]
    with pytest.raises(ValueError, match="closed is not open-weight"):
        build([make_query("q", "a")], docs, miners=(OPEN_SPEC, CLOSED_SPEC))


# Rule two: split=train documents only.


def test_only_train_documents_are_indexed_for_mining(use_ranking):
    retriever = use_ranking("train-b")
    docs = [
        make_doc("train-a", "one"),
        make_doc("train-b", "two"),
        make_doc("held", "three", split="heldout"),
        make_doc("source", "four", split="heldout_source"),
    ]
    build([make_query("q", "train-a")], docs)
    assert retriever.indexed == ["train-a", "train-b"]


def test_a_ranking_outside_the_train_split_is_refused(use_ranking):
    use_ranking("held", "train-b")
    docs = [
        make_doc("train-a", "one"),
        make_doc("train-b", "two"),
        make_doc("held", "three", split="heldout"),
    ]
    with pytest.raises(ValueError, match="outside split=train"):
        build([make_query("q", "train-a")], docs)


@pytest.mark.parametrize("split", ["heldout", "heldout_source", None])
def test_a_query_on_a_document_outside_train_is_refused(no_miner_may_run, split):
    docs = [make_doc("train", "one"), make_doc("other", "two", split=split)]
    with pytest.raises(ValueError, match="documents behind training queries"):
        build([make_query("q", "other")], docs)


def test_a_query_on_an_unknown_document_is_refused(no_miner_may_run):
    with pytest.raises(ValueError, match="documents behind training queries"):
        build([make_query("q", "missing")], [make_doc("train", "one")])


# Rule three: never the positive's answer group.


def test_a_translation_of_the_positive_is_never_a_negative(use_ranking):
    use_ranking("twin-hi", "near-copy", "other")
    docs = [
        make_doc("doc", "the answer", group="g"),
        make_doc("twin-hi", "वही उत्तर", group="g"),
        make_doc("near-copy", "the answer again", group="g"),
        make_doc("other", "a different answer", group="other-group"),
    ]
    rows, _ = build([make_query("q", "doc")], docs)
    assert rows[0].group_id == "g"
    assert rows[0].negative_doc_ids == ["other"]
    assert rows[0].negative_group_ids == ["other-group"]


def test_a_bug_in_choosing_negatives_cannot_reach_the_output(use_ranking, monkeypatch):
    """check_rows is the last line of defence, so it has to work on real output."""
    use_ranking("other")
    monkeypatch.setattr(prepare_module, "pick_negatives", lambda *args: (["twin-hi"], 0))
    docs = [
        make_doc("doc", "the answer", group="g"),
        make_doc("twin-hi", "वही उत्तर", group="g"),
        make_doc("other", "a different answer"),
    ]
    with pytest.raises(ValueError, match="shares an answer group"):
        build([make_query("q", "doc")], docs)


def test_the_positive_itself_is_never_a_negative(use_ranking):
    use_ranking("doc", "other")
    docs = [make_doc("doc", "the answer"), make_doc("other", "a different answer")]
    rows, _ = build([make_query("q", "doc")], docs)
    assert rows[0].negative_doc_ids == ["other"]


def _row(doc, negative) -> TrainRow:
    return TrainRow(
        anchor="q",
        positive=doc_to_text(doc),
        doc_id=doc.doc_id,
        group_id=doc.group_id,
        negatives=[doc_to_text(negative)],
        negative_doc_ids=[negative.doc_id],
        negative_group_ids=[negative.group_id],
    )


def test_check_rows_accepts_a_good_row():
    doc, other = make_doc("doc", "one"), make_doc("other", "two")
    check_rows([_row(doc, other)], [doc, other])


def test_check_rows_refuses_a_held_out_positive():
    doc, other = make_doc("doc", "one", split="heldout"), make_doc("other", "two")
    with pytest.raises(ValueError, match="not split=train"):
        check_rows([_row(doc, other)], [doc, other])


def test_check_rows_refuses_a_held_out_negative():
    doc, other = make_doc("doc", "one"), make_doc("other", "two", split="heldout")
    with pytest.raises(ValueError, match="negative is not split=train"):
        check_rows([_row(doc, other)], [doc, other])


def test_check_rows_refuses_a_negative_from_the_answer_group():
    doc, twin = make_doc("doc", "one", group="g"), make_doc("twin-hi", "दो", group="g")
    with pytest.raises(ValueError, match="shares an answer group"):
        check_rows([_row(doc, twin)], [doc, twin])


def test_check_rows_refuses_rows_from_an_older_corpus():
    doc, other = make_doc("doc", "one"), make_doc("other", "two")
    rebuilt = make_doc("doc", "one, reworded")
    with pytest.raises(ValueError, match="does not match the corpus"):
        check_rows([_row(doc, other)], [rebuilt, other])


def test_check_rows_refuses_uneven_negatives():
    doc, other = make_doc("doc", "one"), make_doc("other", "two")
    short = _row(doc, other).model_copy(
        update={"negatives": [], "negative_doc_ids": [], "negative_group_ids": []}
    )
    with pytest.raises(ValueError, match="different numbers"):
        check_rows([_row(doc, other), short], [doc, other])


# Choosing among what the miners found.


def test_a_document_two_miners_agree_on_beats_one_miner_alone():
    assert fuse_rankings([["a", "b"], ["b", "c"]])[0] == "b"


def test_fusion_ties_break_the_same_way_every_time():
    assert fuse_rankings([["b"], ["a"]]) == ["a", "b"]


def test_a_short_ranking_is_filled_from_outside_the_answer_group():
    groups = {"twin": "g", "hit": "hit", "x": "x", "y": "y"}
    for seed in range(20):  # the filler is random, so one seed could pass by luck
        chosen, filled = pick_negatives(["hit"], "g", groups, 2, random.Random(seed))
        assert chosen[0] == "hit"
        assert chosen[1] in {"x", "y"}
        assert filled == 1


def test_filling_is_repeatable_for_a_seed():
    groups = {name: name for name in "abcdefgh"}
    first = pick_negatives([], "a", groups, 3, random.Random(13))
    second = pick_negatives([], "a", groups, 3, random.Random(13))
    assert first == second


def test_too_small_a_corpus_is_an_error_not_a_short_row():
    with pytest.raises(ValueError, match="too few training documents"):
        pick_negatives([], "g", {"twin": "g", "only": "only"}, 2, random.Random(13))


def test_real_bm25_never_reaches_a_held_out_document():
    """With a real miner, a held-out page is the best match and still goes unused."""
    query = make_query("refund status check", "answer")

    def negatives(split):
        docs = [
            make_doc("answer", "how a refund is paid"),
            make_doc("page", "refund status check refund status", split=split),
            make_doc("other", "pan card reissue"),
        ]
        return build([query], docs, miners=[get_spec("bm25-word")])[0][0].negative_doc_ids

    assert negatives("train") == ["page"]  # proves the page would be picked if allowed
    assert negatives("heldout") == ["other"]


def test_every_row_gets_the_same_number_of_negatives(use_ranking):
    use_ranking("c")
    docs = [make_doc(name, f"text {name}") for name in "abcd"]
    rows, report = build([make_query("first", "a"), make_query("second", "c")], docs, per_query=2)
    assert {len(row.negatives) for row in rows} == {2}
    assert report == {"rows": 2, "documents": 2, "mined_negatives": 1, "random_negatives": 3}


def test_an_empty_query_file_is_an_error():
    with pytest.raises(ValueError, match="no training queries"):
        build([], [make_doc("a", "one")])


def test_prepare_reads_the_files_and_writes_rows(tmp_path, use_ranking, monkeypatch):
    use_ranking("b")
    monkeypatch.setattr(prepare_module, "get_spec", lambda name: OPEN_SPEC)
    docs_path, clean_path, rows_path = (
        tmp_path / name for name in ("d.jsonl", "c.jsonl", "r.jsonl")
    )
    write_jsonl(docs_path, [make_doc("a", "one"), make_doc("b", "two")])
    write_jsonl(clean_path, [make_query("refund kab aayega", "a")])

    report = prepare(tiny_config(), clean_path, docs_path, rows_path)

    assert report["rows"] == 1
    assert read_jsonl(rows_path, TrainRow)[0].negative_doc_ids == ["b"]
