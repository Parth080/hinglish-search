"""Training may steer by dev, and must be unable to read test."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sentence_transformers import SentenceTransformer

from hinglish_search.eval.querysets import QuerySet, load_query_set
from hinglish_search.eval.runner import evaluate
from hinglish_search.schema import Query, write_jsonl
from hinglish_search.train import selection
from hinglish_search.train.config import Prompts
from hinglish_search.train.safety import NanEmbeddingError
from hinglish_search.train.selection import (
    ModelRetriever,
    require_no_test_queries,
    score_model,
    selection_score,
    selection_sets,
    summarize,
)
from test_train_support import (
    build_tiny_model,
    make_doc,
    write_dev_and_test,
    write_query_set,
)

SECRET = "secret test question"


def corpus() -> list:
    return [make_doc("doc-a", "refund takes four weeks"), make_doc("doc-b", "pan card steps")]


def official_set(directory: Path) -> Path:
    write_dev_and_test(directory, "doc-a", "dev question", SECRET)
    write_jsonl(directory / "docs.jsonl", corpus())
    return directory


def plain_set(directory: Path, split: str | None, *texts: str) -> Path:
    write_query_set(directory, split, "doc-a", *texts)
    write_jsonl(directory / "docs.jsonl", corpus())
    return directory


def texts_of(query_set: QuerySet) -> list[str]:
    return [query.text for query in query_set.queries]


# Which sets are chosen.


def test_the_official_dev_split_is_used_when_it_exists(tmp_path):
    official = official_set(tmp_path / "testset")
    plain_set(tmp_path / "proxy" / "one", None, "proxy question")

    [chosen] = selection_sets(official, tmp_path / "proxy")

    assert chosen.split == "dev"
    assert texts_of(chosen) == ["dev question"]


def test_an_official_set_with_only_test_queries_is_never_used(tmp_path):
    official = plain_set(tmp_path / "testset", "test", SECRET)
    plain_set(tmp_path / "proxy" / "one", None, "proxy question")

    [chosen] = selection_sets(official, tmp_path / "proxy")

    assert texts_of(chosen) == ["proxy question"]


def test_an_official_set_before_the_freeze_is_not_used(tmp_path):
    official = plain_set(tmp_path / "testset", None, "not split yet")
    plain_set(tmp_path / "proxy" / "one", None, "proxy question")

    [chosen] = selection_sets(official, tmp_path / "proxy")

    assert texts_of(chosen) == ["proxy question"]


def test_a_split_proxy_gives_only_its_dev_queries(tmp_path):
    """Proxy sets carry dev and test splits too, so this is the usual case."""
    official_set(tmp_path / "proxy" / "split")

    [chosen] = selection_sets(tmp_path / "no-testset", tmp_path / "proxy")

    assert chosen.split == "dev"
    assert texts_of(chosen) == ["dev question"]
    assert set(chosen.judgments) == {"dev-1"}


def test_a_proxy_with_only_test_queries_is_skipped(tmp_path):
    plain_set(tmp_path / "proxy" / "closed", "test", SECRET)
    plain_set(tmp_path / "proxy" / "open", None, "proxy question")

    [chosen] = selection_sets(tmp_path / "no-testset", tmp_path / "proxy")

    assert texts_of(chosen) == ["proxy question"]


def test_a_proxy_mixing_test_and_unsplit_queries_is_skipped(tmp_path):
    directory = tmp_path / "proxy" / "mixed"
    plain_set(directory, None, "unsplit question")
    secret = Query(query_id="s", text=SECRET, provenance="human", author="w", split="test")
    with open(directory / "queries.jsonl", "a", encoding="utf-8") as handle:
        handle.write(secret.model_dump_json() + "\n")
    with open(directory / "qrels.jsonl", "a", encoding="utf-8") as handle:
        handle.write('{"query_id": "s", "doc_id": "doc-a", "relevance": 2, "judge": null}\n')

    assert selection_sets(tmp_path / "no-testset", tmp_path / "proxy") == []


def test_an_unsplit_proxy_hiding_a_test_no_answer_query_is_refused(tmp_path):
    """Its queries look safe, so only the check on the way out can catch this."""
    directory = plain_set(tmp_path / "proxy" / "one", None, "proxy question")
    secret = Query(query_id="n", text=SECRET, provenance="human", author="w", split="test")
    write_jsonl(directory / "no_answer.jsonl", [secret])
    with pytest.raises(ValueError, match="test-split"):
        selection_sets(tmp_path / "no-testset", tmp_path / "proxy")


def test_every_proxy_is_used_in_a_stable_order(tmp_path, monkeypatch):
    plain_set(tmp_path / "proxy" / "two", None, "second")
    plain_set(tmp_path / "proxy" / "one", None, "first")
    listed = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda self: sorted(listed(self), reverse=True))

    chosen = selection_sets(tmp_path / "no-testset", tmp_path / "proxy")

    assert [query_set.name for query_set in chosen] == ["one", "two"]


def test_a_folder_that_is_not_a_query_set_is_skipped(tmp_path):
    plain_set(tmp_path / "proxy" / "one", None, "proxy question")
    (tmp_path / "proxy" / "style").mkdir()
    (tmp_path / "proxy" / "notes.txt").write_text("not a set", encoding="utf-8")

    assert len(selection_sets(tmp_path / "no-testset", tmp_path / "proxy")) == 1


def test_no_query_set_anywhere_means_nothing_to_select_on(tmp_path):
    assert selection_sets(tmp_path / "no-testset", tmp_path / "no-proxy") == []


# The guard itself.


def test_a_test_split_set_is_refused(tmp_path):
    official = official_set(tmp_path / "testset")
    with pytest.raises(ValueError, match="training may not read"):
        require_no_test_queries(load_query_set(official, split="test"))


def test_an_unfiltered_load_of_a_split_set_is_refused(tmp_path):
    official = official_set(tmp_path / "testset")
    with pytest.raises(ValueError, match="test-split"):
        require_no_test_queries(load_query_set(official))


def test_a_dev_set_passes_unchanged(tmp_path):
    official = official_set(tmp_path / "testset")
    dev = load_query_set(official, split="dev")
    assert require_no_test_queries(dev) is dev


def test_a_no_answer_query_from_test_is_refused(tmp_path):
    official = official_set(tmp_path / "testset")
    secret = Query(query_id="n", text=SECRET, provenance="human", author="w", split="test")
    write_jsonl(official / "no_answer.jsonl", [secret])
    with pytest.raises(ValueError, match="test-split"):
        require_no_test_queries(load_query_set(official))


def test_a_judgment_for_an_unlisted_query_is_refused(tmp_path):
    official = official_set(tmp_path / "testset")
    dev = load_query_set(official, split="dev")
    dev.judgments["test-1"] = {"doc-a": 2}
    with pytest.raises(ValueError, match="unlisted"):
        require_no_test_queries(dev)


def test_scoring_refuses_a_test_set_before_anything_is_encoded(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("evaluation started")

    monkeypatch.setattr(selection, "evaluate", fail)
    official = official_set(tmp_path / "testset")
    with pytest.raises(ValueError, match="training may not read"):
        score_model(None, "name", Prompts("", ""), [load_query_set(official, split="test")], 4)


def test_training_code_holds_no_route_to_the_test_split():
    """Every file in train/ is read as text, so a new path to test cannot slip in."""
    source = Path(selection.__file__).parent
    for path in source.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert 'split="test"' not in text, path.name
        assert "split='test'" not in text, path.name


# Searching with the model in memory.


class FixedVectors:
    """A stand-in model that gives each known text a fixed vector."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors
        self.prompts: list[str] = []

    def encode(self, texts, prompt, **kwargs) -> np.ndarray:
        self.prompts.append(prompt)
        return np.array([self.vectors[text] for text in texts], dtype=np.float32)


def retriever_for(model, tmp_path) -> ModelRetriever:
    return ModelRetriever(model, "memory", Prompts("q: ", "d: "), 4, tmp_path / "cache")


def doc_text(doc) -> str:
    return f"{doc.title}\n{doc.text}"


def test_search_returns_the_closest_document_first(tmp_path):
    first, second = corpus()
    model = FixedVectors(
        {doc_text(first): [1.0, 0.0], doc_text(second): [0.0, 1.0], "query": [0.1, 1.0]}
    )
    retriever = retriever_for(model, tmp_path)
    retriever.index([first, second])
    assert retriever.search(["query"], 2) == [["doc-b", "doc-a"]]


def test_documents_and_queries_each_get_their_own_prompt(tmp_path):
    first, second = corpus()
    model = FixedVectors(
        {doc_text(first): [1.0, 0.0], doc_text(second): [0.0, 1.0], "query": [1.0, 1.0]}
    )
    retriever = retriever_for(model, tmp_path)
    retriever.index([first, second])
    retriever.search(["query"], 1)
    assert model.prompts == ["d: ", "q: "]


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_broken_embedding_stops_scoring(tmp_path, value):
    first, second = corpus()
    model = FixedVectors({doc_text(first): [value, 0.0], doc_text(second): [0.0, 1.0]})
    with pytest.raises(NanEmbeddingError, match="memory"):
        retriever_for(model, tmp_path).index([first, second])


def test_an_all_zero_embedding_stops_scoring(tmp_path):
    first, second = corpus()
    model = FixedVectors({doc_text(first): [0.0, 0.0], doc_text(second): [0.0, 1.0]})
    with pytest.raises(NanEmbeddingError):
        retriever_for(model, tmp_path).index([first, second])


def test_scoring_twice_never_reuses_vectors_from_older_weights(tmp_path):
    """The model keeps its name while its weights change, so a stale cache would lie."""
    path = build_tiny_model(tmp_path / "tiny")
    query_set = load_query_set(plain_set(tmp_path / "set", None, "refund kab"))
    model = SentenceTransformer(path, device="cpu")
    prompts_used: list[str] = []
    real_encode = model.encode

    def record(texts, **kwargs):
        prompts_used.append(kwargs["prompt"])
        return real_encode(texts, **kwargs)

    model.encode = record
    score_model(model, "same-name", Prompts("q: ", "d: "), [query_set], 4)
    score_model(model, "same-name", Prompts("q: ", "d: "), [query_set], 4)

    assert prompts_used.count("d: ") == 2  # documents encoded afresh on both calls


# Turning results into a decision.


def test_selection_score_averages_over_the_sets():
    results = {
        "one": {"overall": {"mrr": {"mean": 0.25}}},
        "two": {"overall": {"mrr": {"mean": 0.75}}},
    }
    assert selection_score(results, "mrr") == 0.5


def test_summary_keeps_the_means_and_the_stamp_and_drops_per_query_rows(tmp_path):
    query_set = load_query_set(plain_set(tmp_path / "set", None, "refund kab"))
    first, second = corpus()
    model = FixedVectors(
        {doc_text(first): [1.0, 0.0], doc_text(second): [0.0, 1.0], "refund kab": [1.0, 0.0]}
    )
    result = evaluate(retriever_for(model, tmp_path), query_set)

    summary = summarize({"set": result})["set"]

    assert summary["overall"]["mrr"] == 1.0
    assert summary["en"]["n"] == 1
    assert summary["hi"] == {"n": 0}
    assert summary["stamp"].startswith("NOT A BENCHMARK RESULT")
    assert "per_query" not in str(summary)
