"""Every expected value here is worked out by hand, not copied from the code."""

import math

import numpy as np
import pytest

from hinglish_search.metrics import (
    QueryScore,
    bootstrap_ci,
    collapse_judgments,
    collapse_ranking,
    mean_scores,
    paired_bootstrap,
    score_query,
    score_run,
    scores_by_tag,
    unjudged_at_k,
)


def test_perfect_single_answer():
    score = score_query(["a", "b", "c"], {"a": 2}, k=10)
    assert score == QueryScore(top1=1.0, hit=1.0, recall=1.0, mrr=1.0, ndcg=1.0)


def test_answer_at_rank_three():
    score = score_query(["x", "y", "a"], {"a": 2}, k=10)
    assert score.top1 == 0.0
    assert score.hit == 1.0
    assert score.recall == 1.0
    assert score.mrr == pytest.approx(1 / 3)
    # gain 3 at rank 3 is 3 / log2(4) = 1.5. Ideal is 3 / log2(2) = 3. Ratio 0.5.
    assert score.ndcg == pytest.approx(0.5)


def test_answer_just_inside_and_just_outside_cutoff():
    ranking = [f"d{i}" for i in range(1, 12)]
    inside = score_query(ranking, {"d10": 2}, k=10)
    outside = score_query(ranking, {"d11": 2}, k=10)
    assert inside.hit == 1.0
    assert inside.mrr == pytest.approx(0.1)
    assert outside == QueryScore(top1=0.0, hit=0.0, recall=0.0, mrr=0.0, ndcg=0.0)


def test_recall_with_two_answers_one_found():
    score = score_query(["a", "x"], {"a": 2, "b": 2}, k=10)
    assert score.hit == 1.0
    assert score.recall == 0.5
    assert score.mrr == 1.0
    # DCG = 3 / log2(2) = 3. Ideal = 3 + 3 / log2(3).
    assert score.ndcg == pytest.approx(3 / (3 + 3 / math.log2(3)))


def test_graded_relevance_prefers_the_better_answer_first():
    gold = {"best": 2, "partial": 1}
    good_order = score_query(["best", "partial"], gold, k=10)
    bad_order = score_query(["partial", "best"], gold, k=10)
    assert good_order.ndcg == pytest.approx(1.0)
    # DCG = 1 / 1 + 3 / log2(3). Ideal = 3 / 1 + 1 / log2(3).
    expected = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert bad_order.ndcg == pytest.approx(expected)
    assert bad_order.ndcg < good_order.ndcg


def test_no_gold_is_an_error():
    with pytest.raises(ValueError):
        score_query(["a"], {}, k=10)


def test_bad_cutoff_is_an_error():
    with pytest.raises(ValueError):
        score_query(["a"], {"a": 2}, k=0)


def test_collapse_ranking_keeps_best_position_of_each_group():
    groups = {"en1": "g1", "hi1": "g1", "en2": "g2"}
    assert collapse_ranking(["hi1", "en2", "en1", "solo"], groups) == ["g1", "g2", "solo"]


def test_collapse_judgments_takes_the_strongest():
    groups = {"a": "g", "b": "g"}
    assert collapse_judgments({"a": 1, "b": 2, "c": 2}, groups) == {"g": 2, "c": 2}


def test_translation_of_gold_counts_as_correct():
    groups = {"faq_en": "g1", "faq_hi": "g1"}
    scores = score_run({"q1": ["faq_hi", "other"]}, {"q1": {"faq_en": 2}}, groups)
    assert scores["q1"].hit == 1.0
    assert scores["q1"].mrr == 1.0


def test_duplicates_do_not_push_the_answer_down():
    groups = {"dup1": "g", "dup2": "g", "dup3": "g"}
    scores = score_run({"q1": ["dup1", "dup2", "dup3", "gold"]}, {"q1": {"gold": 2}}, groups)
    assert scores["q1"].mrr == pytest.approx(1 / 2)


def test_duplicate_group_cannot_earn_double_credit():
    groups = {"a1": "g", "a2": "g"}
    scores = score_run({"q1": ["a1", "a2"]}, {"q1": {"a1": 2, "a2": 2}}, groups)
    assert scores["q1"].recall == 1.0
    assert scores["q1"].ndcg == pytest.approx(1.0)


def test_missing_query_in_run_fails_loudly():
    with pytest.raises(ValueError, match="no results"):
        score_run({"q1": ["a"]}, {"q1": {"a": 2}, "q2": {"b": 2}})


def test_mean_scores_includes_failures_as_zero():
    scores = {
        "q1": QueryScore(top1=1.0, hit=1.0, recall=1.0, mrr=1.0, ndcg=1.0),
        "q2": QueryScore(top1=0.0, hit=0.0, recall=0.0, mrr=0.0, ndcg=0.0),
    }
    means = mean_scores(scores)
    assert means["hit"] == 0.5
    assert means["n"] == 2


def test_scores_by_tag_counts_a_query_in_every_tag():
    scores = {
        "q1": QueryScore(top1=1.0, hit=1.0, recall=1.0, mrr=1.0, ndcg=1.0),
        "q2": QueryScore(top1=0.0, hit=0.0, recall=0.0, mrr=0.0, ndcg=0.0),
    }
    tags = {"q1": ["typo", "short"], "q2": ["typo"]}
    by_tag = scores_by_tag(scores, tags)
    assert by_tag["typo"]["hit"] == 0.5
    assert by_tag["typo"]["n"] == 2
    assert by_tag["short"]["hit"] == 1.0
    assert by_tag["short"]["n"] == 1


def test_bootstrap_ci_brackets_the_mean_and_is_repeatable():
    values = [0.0] * 50 + [1.0] * 50
    low, high = bootstrap_ci(values)
    assert low < 0.5 < high
    assert high - low < 0.3
    assert bootstrap_ci(values) == (low, high)


def test_bootstrap_ci_of_constant_values_has_no_width():
    assert bootstrap_ci([1.0] * 20) == (1.0, 1.0)


def test_paired_bootstrap_finds_a_clear_gain():
    model = np.ones(100)
    baseline = np.concatenate([np.zeros(70), np.ones(30)])
    result = paired_bootstrap(model, baseline)
    assert result["mean_diff"] == pytest.approx(0.7)
    assert result["ci_low"] > 0
    assert result["p_two_sided"] < 0.01
    assert result["p_two_sided"] > 0


def test_paired_bootstrap_sees_no_gain_between_equal_systems():
    values = np.array([0.0, 1.0] * 50)
    result = paired_bootstrap(values, values.copy())
    assert result["mean_diff"] == 0.0
    assert result["p_two_sided"] == 1.0


def test_paired_bootstrap_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        paired_bootstrap([1.0, 0.0], [1.0])


def test_top1_needs_the_first_result_to_be_right():
    assert score_query(["a", "x"], {"a": 2}).top1 == 1.0
    assert score_query(["x", "a"], {"a": 2}).top1 == 0.0
    assert score_query([], {"a": 2}).top1 == 0.0


def test_a_judged_wrong_document_is_not_an_answer():
    scores = score_run({"q1": ["a", "b"]}, {"q1": {"a": 0, "b": 2}})
    assert scores["q1"].mrr == pytest.approx(1 / 2)


def test_unjudged_counts_only_documents_nobody_looked_at():
    run = {"q1": ["judged_wrong", "gold", "mystery", "other"]}
    judgments = {"q1": {"judged_wrong": 0, "gold": 2}}
    assert unjudged_at_k(run, judgments, k=4) == pytest.approx(2 / 4)
    assert unjudged_at_k(run, judgments, k=2) == 0.0


def test_unjudged_treats_a_translation_of_a_judged_document_as_judged():
    run = {"q1": ["hi_copy"]}
    assert unjudged_at_k(run, {"q1": {"en_copy": 2}}, {"hi_copy": "g", "en_copy": "g"}) == 0.0
