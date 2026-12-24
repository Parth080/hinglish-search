import math

import pytest
from sklearn.metrics import cohen_kappa_score

from hinglish_search.annotate.agreement import (
    agreement_report,
    cohens_kappa,
    compare,
    format_agreement,
)
from hinglish_search.annotate.judging import mark_no_answer, save_judgment
from hinglish_search.schema import Qrel
from test_annotate_support import judging_set


def qrel(query_id: str, doc_id: str, relevance: int, judge: str) -> Qrel:
    return Qrel(query_id=query_id, doc_id=doc_id, relevance=relevance, judge=judge)


def test_kappa_on_a_worked_example():
    # Agreement 0.70. Chance: 0.5 * 0.6 + 0.5 * 0.4 = 0.50. So (0.70 - 0.50) / 0.50 = 0.4.
    first = [1] * 5 + [0] * 5
    second = [1, 1, 1, 1, 0, 1, 1, 0, 0, 0]
    assert cohens_kappa(first, second) == pytest.approx(0.4)


def test_kappa_matches_scikit_learn_on_three_grades():
    first = [0, 0, 0, 1, 2, 2, 0, 1, 2, 0, 0, 1]
    second = [0, 0, 1, 1, 2, 1, 0, 0, 2, 0, 2, 1]
    assert cohens_kappa(first, second) == pytest.approx(cohen_kappa_score(first, second))


def test_perfect_agreement_scores_one():
    assert cohens_kappa([0, 1, 2], [0, 1, 2]) == pytest.approx(1.0)


def test_agreement_at_chance_scores_zero():
    assert cohens_kappa([0, 0, 1, 1], [0, 1, 0, 1]) == pytest.approx(0.0)


def test_opposite_labels_score_below_zero():
    assert cohens_kappa([0, 1], [1, 0]) < 0


def test_one_shared_label_proves_nothing():
    assert math.isnan(cohens_kappa([0, 0, 0], [0, 0, 0]))


def test_a_dominant_label_does_not_flatter_kappa():
    first = [0] * 18 + [2, 2]
    second = [0] * 18 + [2, 0]
    raw = sum(left == right for left, right in zip(first, second)) / len(first)
    assert raw == pytest.approx(0.95)
    assert cohens_kappa(first, second) < raw


def test_no_items_is_not_a_score():
    assert math.isnan(cohens_kappa([], []))


def test_unequal_lists_are_an_error():
    with pytest.raises(ValueError, match="label for every item"):
        cohens_kappa([0], [0, 1])


def test_only_documents_both_people_judged_are_compared():
    report = compare(
        [qrel("q1", "d1", 2, "anu"), qrel("q1", "d2", 0, "anu")],
        [qrel("q1", "d1", 2, "bala"), qrel("q1", "d9", 1, "bala")],
    )
    assert report.pairs == 1
    assert report.queries == 1


def test_the_report_counts_grades_and_lists_disagreements():
    report = compare(
        [qrel("q1", "d1", 2, "anu"), qrel("q1", "d2", 0, "anu"), qrel("q2", "d3", 1, "anu")],
        [qrel("q1", "d1", 2, "bala"), qrel("q1", "d2", 1, "bala"), qrel("q2", "d3", 1, "bala")],
    )
    assert report.pairs == 3
    assert report.queries == 2
    assert report.observed == pytest.approx(2 / 3)
    assert report.confusion == [[0, 1, 0], [0, 1, 0], [0, 0, 1]]
    assert [(item.doc_id, item.first, item.second) for item in report.disagreements] == [
        ("d2", 0, 1)
    ]


def test_helps_kappa_ignores_the_border_between_one_and_two():
    first = [qrel("q", f"d{index}", grade, "anu") for index, grade in enumerate([0, 1, 2, 0])]
    second = [qrel("q", f"d{index}", grade, "bala") for index, grade in enumerate([0, 2, 1, 0])]
    report = compare(first, second)
    assert report.helps_kappa == pytest.approx(1.0)
    assert report.kappa < 1.0


def test_one_person_cannot_agree_with_themselves():
    with pytest.raises(ValueError, match="both sides"):
        compare([qrel("q1", "d1", 2, "anu")], [qrel("q1", "d1", 2, "anu")])


def test_an_empty_comparison_reports_no_score():
    report = compare([], [])
    assert report.pairs == 0
    assert math.isnan(report.kappa)
    assert math.isnan(report.observed)


def test_the_report_reads_the_second_judges_file(tmp_path):
    built = judging_set(tmp_path, {"mera paisa": ["d1", "d2"]})
    query_id = built.store.queries()[0].query_id
    save_judgment(built.store, built.corpus, "anu", query_id, "d1", 2)
    save_judgment(built.store, built.corpus, "anu", query_id, "d2", 0)
    save_judgment(built.store, built.corpus, "bala", query_id, "d1", 2, mode="second")
    save_judgment(built.store, built.corpus, "bala", query_id, "d2", 0, mode="second")
    report = agreement_report(built.store)
    assert report.pairs == 2
    assert report.kappa == pytest.approx(1.0)


def test_the_zeros_of_a_no_answer_query_still_count(tmp_path):
    built = judging_set(tmp_path, {"mera paisa": ["d1"]})
    query_id = built.store.queries()[0].query_id
    save_judgment(built.store, built.corpus, "anu", query_id, "d1", 0)
    mark_no_answer(built.store, "anu", query_id)
    save_judgment(built.store, built.corpus, "bala", query_id, "d1", 1, mode="second")
    assert agreement_report(built.store).pairs == 1


def test_the_text_report_shows_the_numbers_and_what_to_discuss():
    report = compare(
        [qrel("q1", "d1", 2, "anu"), qrel("q1", "d2", 0, "anu")],
        [qrel("q1", "d1", 2, "bala"), qrel("q1", "d2", 1, "bala")],
    )
    text = format_agreement(report)
    assert "Cohen's kappa" in text
    assert "q1 d2: 0 vs 1" in text
