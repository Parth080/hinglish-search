"""The English and Hindi checks, run through real evaluation code on local data."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from datasets import Dataset
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.evaluation import NanoBEIREvaluator

from hinglish_search.eval.querysets import load_query_set
from hinglish_search.schema import write_jsonl
from hinglish_search.train import regression
from hinglish_search.train.config import Prompts
from hinglish_search.train.regression import (
    Check,
    check_regression,
    english_evaluator,
    english_score,
    hindi_score,
)
from hinglish_search.train.selection import score_model
from test_train_support import build_tiny_model, make_doc, write_query_set

PROMPTS = Prompts("query: ", "doc: ")


class LocalNanoBEIR(NanoBEIREvaluator):
    """The real evaluator, reading tiny saved data instead of downloading."""

    def _load_dataset_subset_split(self, subset, split, required_columns):
        rows = {
            "corpus": [
                {"_id": "d1", "text": "how refunds work"},
                {"_id": "d2", "text": "how to file a return"},
            ],
            "queries": [{"_id": "q1", "text": "refund"}],
            "qrels": [{"query-id": "q1", "corpus-id": "d1"}],
        }
        return Dataset.from_list(rows[subset])


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory) -> SentenceTransformer:
    path = build_tiny_model(tmp_path_factory.mktemp("tiny"))
    return SentenceTransformer(path, device="cpu")


@pytest.fixture
def local_nanobeir(monkeypatch):
    monkeypatch.setattr(regression, "NanoBEIREvaluator", LocalNanoBEIR)


# NanoBEIR.


def test_english_score_comes_from_the_real_evaluator(tiny_model, local_nanobeir):
    evaluator = english_evaluator(PROMPTS, ["msmarco"], 4)
    assert 0.0 <= english_score(tiny_model, evaluator) <= 1.0
    assert evaluator.primary_metric.endswith("ndcg@10")


def test_one_evaluator_encodes_each_model_afresh(tmp_path, local_nanobeir):
    """Base and tuned share an evaluator, so it must not reuse the first model's vectors."""
    first = SentenceTransformer(build_tiny_model(tmp_path / "first"), device="cpu")
    second = SentenceTransformer(build_tiny_model(tmp_path / "second"), device="cpu")
    evaluator = english_evaluator(PROMPTS, ["msmarco"], 4)
    english_score(first, evaluator)
    with patch.object(second, "encode_document", wraps=second.encode_document) as encode:
        english_score(second, evaluator)
    assert encode.called


def test_nanobeir_uses_the_models_prompts(local_nanobeir):
    inner = english_evaluator(PROMPTS, ["msmarco"], 4).evaluators[0]
    assert inner.query_prompt == "query: "
    assert inner.corpus_prompt == "doc: "


def test_nanobeir_leaves_no_csv_behind(local_nanobeir):
    assert english_evaluator(PROMPTS, ["msmarco"], 4).write_csv is False


def test_no_dataset_list_means_the_whole_collection(local_nanobeir):
    assert len(english_evaluator(PROMPTS, None, 4).dataset_names) == 13


# The Hindi check.


class FixedVectors:
    """Puts the Hindi twin far from the query, and the English copy right on it."""

    def __init__(self, hindi_angle: float) -> None:
        self.hindi = [np.cos(hindi_angle), np.sin(hindi_angle)]

    def encode(self, texts, prompt, **kwargs) -> np.ndarray:
        vectors = []
        for text in texts:
            if "उत्तर" in text:
                vectors.append(self.hindi)
            elif "wrong" in text:
                vectors.append([0.6, 0.8])
            else:
                vectors.append([1.0, 0.0])
        return np.array(vectors, dtype=np.float32)


@pytest.fixture
def twin_set(tmp_path):
    """One question whose answer exists in English and Hindi, plus a wrong Hindi page."""
    directory = tmp_path / "set"
    docs = [
        make_doc("answer", "the answer", group="g"),
        make_doc("answer-hi", "सही उत्तर", group="g"),
        make_doc("wrong-hi", "wrong page in hindi"),
    ]
    write_query_set(directory, None, "answer", "question")
    write_jsonl(directory / "docs.jsonl", docs)
    return load_query_set(directory)


def test_hindi_score_is_blind_to_the_english_twin(twin_set):
    """A model that fails on Hindi scores perfectly in a mixed index, but not here."""
    weak_on_hindi = FixedVectors(np.pi / 2)
    mixed = score_model(weak_on_hindi, "bad", PROMPTS, [twin_set], 4)["set"]
    assert mixed["overall"]["ndcg"]["mean"] == 1.0

    assert hindi_score(FixedVectors(0.0), "good", PROMPTS, [twin_set], 4) == 1.0
    assert hindi_score(weak_on_hindi, "bad", PROMPTS, [twin_set], 4) < 1.0


def test_hindi_score_is_none_without_hindi_documents(tmp_path):
    directory = tmp_path / "english"
    write_query_set(directory, None, "doc", "question")
    write_jsonl(directory / "docs.jsonl", [make_doc("doc", "text")])
    query_set = load_query_set(directory)
    assert hindi_score(FixedVectors(0.0), "model", PROMPTS, [query_set], 4) is None


def test_hindi_score_averages_only_the_sets_that_can_measure_it(twin_set, tmp_path):
    directory = tmp_path / "english"
    write_query_set(directory, None, "doc", "question")
    write_jsonl(directory / "docs.jsonl", [make_doc("doc", "text")])
    english_only = load_query_set(directory)
    both = hindi_score(FixedVectors(0.0), "model", PROMPTS, [twin_set, english_only], 4)
    assert both == 1.0


# Before, after and the tolerance.


@pytest.mark.parametrize(
    ("before", "after", "flagged"),
    [
        (0.80, 0.78, True),  # a real drop
        (0.80, 0.795, False),  # inside the tolerance
        (0.80, 0.85, False),  # a gain
    ],
)
def test_only_a_drop_beyond_the_tolerance_is_flagged(before, after, flagged):
    assert Check("check", before, after, tolerance=0.01).flagged is flagged


def test_a_drop_exactly_at_the_tolerance_is_allowed():
    assert Check("check", 0.5, 0.25, tolerance=0.25).flagged is False


def test_drop_is_measured_before_minus_after():
    assert Check("check", 0.75, 0.5, 0.0).drop == 0.25


class ScriptedEvaluator:
    """Gives each model a chosen English score."""

    primary_metric = "ndcg"

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores

    def __call__(self, model) -> dict[str, float]:
        return {"ndcg": self.scores[model]}


def report_for(monkeypatch, english, hindi, tolerance=0.01) -> dict:
    scripted = iter(hindi)
    monkeypatch.setattr(regression, "hindi_score", lambda *args: next(scripted))
    evaluator = ScriptedEvaluator(dict(zip(("base", "tuned"), english)))
    return check_regression("base", "tuned", PROMPTS, [], evaluator, tolerance, 4)


def test_report_shows_before_and_after_for_both_checks(monkeypatch):
    report = report_for(monkeypatch, (0.8, 0.8), (0.7, 0.7))
    english, hindi = report["checks"]
    assert (english["name"], english["before"], english["after"]) == ("english_nanobeir", 0.8, 0.8)
    assert (hindi["name"], hindi["before"], hindi["after"]) == ("hindi_hi_only", 0.7, 0.7)
    assert report["flagged"] == []


def test_an_english_drop_is_flagged_by_name(monkeypatch):
    report = report_for(monkeypatch, (0.8, 0.7), (0.7, 0.7))
    assert report["flagged"] == ["english_nanobeir"]
    assert report["checks"][0]["drop"] == pytest.approx(0.1)


def test_a_hindi_drop_is_flagged_by_name(monkeypatch):
    report = report_for(monkeypatch, (0.8, 0.8), (0.75, 0.7))
    assert report["flagged"] == ["hindi_hi_only"]


def test_a_missing_hindi_measure_is_reported_not_passed(monkeypatch):
    report = report_for(monkeypatch, (0.8, 0.8), (None, None))
    assert [check["name"] for check in report["checks"]] == ["english_nanobeir"]
    assert report["unmeasured"] == ["hindi_hi_only"]


@pytest.mark.parametrize("hindi", [(0.7, None), (None, 0.7)])
def test_hindi_measured_on_one_side_only_is_not_a_comparison(monkeypatch, hindi):
    report = report_for(monkeypatch, (0.8, 0.8), hindi)
    assert report["unmeasured"] == ["hindi_hi_only"]


def test_the_report_is_plain_json_values(monkeypatch):
    report = report_for(monkeypatch, (0.8, 0.7), (0.7, 0.7))
    assert all(isinstance(check["drop"], float) for check in report["checks"])
    assert report["tolerance"] == 0.01


class LengthRecorder:
    """A stand-in model that remembers the length it was scored at."""

    def __init__(self, length: int) -> None:
        self.max_seq_length = length
        self.scored_at: int | None = None

    def __iter__(self):
        return iter(())  # no modules, so only max_seq_length is set


class RecordingEvaluator:
    primary_metric = "ndcg"

    def __call__(self, model) -> dict[str, float]:
        model.scored_at = model.max_seq_length
        return {"ndcg": 0.5}


def test_the_english_cap_applies_to_both_models_and_is_undone(monkeypatch):
    monkeypatch.setattr(regression, "hindi_score", lambda *args: None)
    base, tuned = LengthRecorder(8192), LengthRecorder(8192)
    report = check_regression(base, tuned, PROMPTS, [], RecordingEvaluator(), 0.01, 4, 512)
    assert (base.scored_at, tuned.scored_at) == (512, 512)
    assert (base.max_seq_length, tuned.max_seq_length) == (8192, 8192)
    assert report["english_max_length"] == 512


def test_no_english_cap_scores_at_the_models_own_length(monkeypatch):
    monkeypatch.setattr(regression, "hindi_score", lambda *args: None)
    base, tuned = LengthRecorder(8192), LengthRecorder(8192)
    check_regression(base, tuned, PROMPTS, [], RecordingEvaluator(), 0.01, 4)
    assert (base.scored_at, tuned.scored_at) == (8192, 8192)


def test_the_cap_never_lengthens_a_shorter_model():
    model = LengthRecorder(256)
    with regression.capped_length(model, 512):
        assert model.max_seq_length == 256
    assert model.max_seq_length == 256
