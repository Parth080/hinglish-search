import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from hinglish_search.eval.querysets import QuerySet, load_query_set
from hinglish_search.eval.retrievers import Retriever
from hinglish_search.eval.runner import (
    evaluate,
    fix_threshold,
    run_spec,
    run_specs,
    save_result,
)
from hinglish_search.eval.specs import get_spec
from hinglish_search.schema import Doc
from hinglish_search.testset import check_gate

TINY = Path(__file__).parent / "fixtures" / "eval" / "tiny"
DOCS_PATH = TINY / "docs.jsonl"

# Hand-checked against the fixture's qrels. In the comments, "rank" is after collapsing
# answer groups.
RANKINGS = {
    "q1": ["tax-refund-hi", "tax-refund-en", "air-refund-en"],  # rank 1, through the twin
    "q2": ["bank-card-en", "tax-pan-hi", "tax-pan-en"],  # rank 2
    "q3": ["griev-file-en", "bank-card-en"],  # rank 2
    "q4": ["bank-fraud-hi", "tax-refund-en"],  # rank 1, only through the Hindi twin
    "q5": ["tax-refund-en", "air-refund-en"],  # rank 2
    "q6": ["griev-file-en", "griev-status-hi"],  # rank 1, the partial answer
}
Q = {
    "q1": "mera income tax refund kab aayega",
    "q2": "pan aadhaar se link kaise kare",
    "q3": "debit card kho gaya ab kya karu",
    "q4": "mere account se bina bataye paise kat gaye",
    "q5": "flight cancel ho gayi paise wapas kaise milenge",
    "q6": "शिकायत ka status kaise dekhe",
    "q7": "flight delay ho gayi to kya milega",
    "q8": "public grievance kaise file kare",
}


class FakeRetriever(Retriever):
    """Replays a fixed ranking per query id, and fixed scores per query text."""

    def __init__(
        self,
        rankings: Mapping[str, Sequence[str]],
        scores: Mapping[str, float] | None = None,
        name: str = "fake",
    ) -> None:
        self.name = name
        self.rankings = {Q[query_id]: list(ranking) for query_id, ranking in rankings.items()}
        self.scores = scores
        self.indexed: list[Doc] = []
        self.asked_k: list[int] = []

    def index(self, docs: Sequence[Doc]) -> None:
        self.indexed = list(docs)

    def search(self, queries: Sequence[str], k: int) -> list[list[str]]:
        self.asked_k.append(k)
        return [self.rankings.get(query, [])[:k] for query in queries]

    def top_scores(self, queries: Sequence[str]) -> list[float] | None:
        if self.scores is None:
            return None
        return [self.scores[query] for query in queries]


@pytest.fixture()
def test_set() -> QuerySet:
    return load_query_set(TINY, split="test")


@pytest.fixture()
def result(test_set: QuerySet) -> dict:
    return evaluate(FakeRetriever(RANKINGS), test_set)


def test_overall_metrics_are_scored_on_answer_groups(result: dict) -> None:
    assert result["overall"]["n"] == 6
    assert result["overall"]["mrr"]["mean"] == pytest.approx(4.5 / 6)
    assert result["overall"]["top1"]["mean"] == pytest.approx(3 / 6)


def test_overall_metrics_carry_95_percent_intervals(result: dict) -> None:
    for metric in ("mrr", "ndcg", "top1", "hit", "recall"):
        block = result["overall"][metric]
        assert block["ci_low"] <= block["mean"] <= block["ci_high"]
    assert result["overall"]["mrr"]["ci_low"] < result["overall"]["mrr"]["ci_high"]


def test_per_query_scores_support_paired_tests(result: dict) -> None:
    assert set(result["per_query"]) == set(RANKINGS)
    assert result["per_query"]["q2"]["mrr"] == pytest.approx(0.5)
    assert result["per_query"]["q4"]["top1"] == 1.0


def test_unjudged_counts_results_nobody_checked(result: dict) -> None:
    # 12 groups shown across six queries. Unchecked: bank-card for q2, griev-file for
    # q3 and tax-refund for q4. A zero judgment counts as checked.
    assert result["overall"]["unjudged_at_k"] == pytest.approx(3 / 12)


def test_tag_slice(result: dict) -> None:
    tags = result["slices"]["tag"]
    assert tags["roman_hindi"]["n"] == 3
    assert tags["roman_hindi"]["mrr"]["mean"] == pytest.approx(2.5 / 3)
    assert tags["casual"]["mrr"]["mean"] == pytest.approx(0.5)
    assert tags["mixed_script"]["mrr"]["mean"] == pytest.approx(1.0)


def test_domain_slice_uses_gold_documents_only(result: dict) -> None:
    domains = result["slices"]["domain"]
    # q5 judged a tax document as wrong, so q5 must stay out of the tax slice.
    assert domains["tax"]["n"] == 2
    assert domains["tax"]["mrr"]["mean"] == pytest.approx(0.75)
    assert domains["air_travel"]["n"] == 1
    assert domains["grievance"]["n"] == 1


def test_document_split_slice_names_seen_and_held_out(result: dict) -> None:
    splits = result["slices"]["doc_split"]
    assert set(splits) == {"seen", "heldout", "heldout_source"}
    # q6 has gold on both sides, so it counts in both.
    assert splits["seen"]["n"] == 3
    assert splits["seen"]["mrr"]["mean"] == pytest.approx(2.5 / 3)
    assert splits["heldout"]["n"] == 3
    assert splits["heldout"]["mrr"]["mean"] == pytest.approx(2.5 / 3)
    assert splits["heldout_source"]["mrr"]["mean"] == pytest.approx(0.5)


def test_writer_slice(result: dict) -> None:
    writers = result["slices"]["writer"]
    assert writers["w1"]["mrr"]["mean"] == pytest.approx(2.0 / 3)
    assert writers["w2"]["mrr"]["mean"] == pytest.approx(2.5 / 3)


def test_headline_slice_is_test_queries_with_held_out_gold(result: dict) -> None:
    headline = result["headline"]
    assert headline["query_ids"] == ["q2", "q4", "q5", "q6"]
    assert headline["n"] == 4
    assert headline["mrr"]["mean"] == pytest.approx(0.75)
    assert headline["unjudged_at_k"] == pytest.approx(2 / 8)


def test_headline_is_absent_on_dev() -> None:
    rankings = {"q7": ["air-delay-en"], "q8": ["griev-file-en"]}
    outcome = evaluate(FakeRetriever(rankings), load_query_set(TINY, split="dev"))
    assert outcome["headline"] is None


def test_english_view_takes_away_credit_from_a_hindi_twin(result: dict) -> None:
    english = result["language"]["en"]
    # q4 ranked only the Hindi copy, so the mixed view gave it full marks. Here it gets none.
    assert result["per_query"]["q4"]["mrr"] == 1.0
    assert english["per_query"]["q4"]["mrr"] == 0.0
    assert english["n"] == 6
    assert english["mrr"]["mean"] == pytest.approx(3.5 / 6)


def test_hindi_view_keeps_only_queries_with_a_hindi_gold_group(result: dict) -> None:
    hindi = result["language"]["hi"]
    # q3 and q5 have gold with no Hindi copy, so they cannot be scored here.
    assert set(hindi["per_query"]) == {"q1", "q2", "q4", "q6"}
    assert hindi["n"] == 4
    assert hindi["mrr"]["mean"] == pytest.approx(1.0)


def test_language_view_drops_gold_groups_that_cannot_be_found(result: dict) -> None:
    # q6's main answer exists only in Hindi. Left in, it would cap EN-only recall at 0.5
    # for a miss no English ranking could avoid.
    assert result["language"]["en"]["per_query"]["q6"]["recall"] == pytest.approx(1.0)
    assert result["language"]["hi"]["per_query"]["q6"]["recall"] == pytest.approx(0.5)


def test_language_view_ranks_only_documents_in_that_language(test_set: QuerySet) -> None:
    rankings = dict(RANKINGS, q2=["tax-pan-hi", "bank-fraud-hi", "tax-pan-en"])
    outcome = evaluate(FakeRetriever(rankings), test_set)
    assert outcome["per_query"]["q2"]["mrr"] == 1.0
    assert outcome["language"]["en"]["per_query"]["q2"]["mrr"] == 1.0
    rankings = dict(RANKINGS, q2=["bank-fraud-hi", "tax-pan-en"])
    outcome = evaluate(FakeRetriever(rankings), test_set)
    assert outcome["per_query"]["q2"]["mrr"] == pytest.approx(0.5)
    assert outcome["language"]["en"]["per_query"]["q2"]["mrr"] == 1.0


def test_language_view_reports_the_index_spread_and_short_rankings(result: dict) -> None:
    hindi = result["language"]["hi"]
    assert hindi["index_domains"] == {"banking": 1, "grievance": 2, "tax": 2}
    assert hindi["short_rankings"] == 4  # every fake ranking holds under ten Hindi documents


def test_language_view_with_no_query_is_a_valid_empty_block(test_set: QuerySet) -> None:
    english_only = replace(
        test_set,
        queries=[q for q in test_set.queries if q.query_id in ("q3", "q5")],
        judgments={q: test_set.judgments[q] for q in ("q3", "q5")},
    )
    outcome = evaluate(FakeRetriever(RANKINGS), english_only)
    assert outcome["language"]["hi"]["n"] == 0
    assert outcome["language"]["hi"]["unjudged_at_k"] is None
    json.dumps(outcome, allow_nan=False)


def test_search_runs_at_depth_so_language_views_reach_deep_results(test_set: QuerySet) -> None:
    # The only Hindi hit for q2 sits below 150 English results that are not in the corpus.
    filler = [f"english-filler-{rank}" for rank in range(150)]
    rankings = dict(RANKINGS, q2=[*filler, "tax-pan-hi"])
    retriever = FakeRetriever(rankings)
    deep = evaluate(retriever, test_set, k=10, depth=200)
    assert retriever.asked_k == [200]
    assert deep["language"]["hi"]["per_query"]["q2"]["mrr"] == 1.0

    shallow = evaluate(FakeRetriever(rankings), test_set, k=10, depth=100)
    assert shallow["language"]["hi"]["per_query"]["q2"]["mrr"] == 0.0


def test_metrics_stop_at_k_even_though_search_goes_deeper(test_set: QuerySet) -> None:
    filler = [f"filler-{rank}" for rank in range(10)]
    rankings = dict(RANKINGS, q1=[*filler, "tax-refund-en"])
    outcome = evaluate(FakeRetriever(rankings), test_set, k=10, depth=200)
    assert outcome["per_query"]["q1"]["hit"] == 0.0


def test_depth_below_k_is_refused(test_set: QuerySet) -> None:
    with pytest.raises(ValueError, match="depth"):
        evaluate(FakeRetriever(RANKINGS), test_set, k=10, depth=5)


def test_a_retriever_that_drops_queries_fails_the_run(test_set: QuerySet) -> None:
    class Short(FakeRetriever):
        def search(self, queries: Sequence[str], k: int) -> list[list[str]]:
            return super().search(queries, k)[:-1]

    with pytest.raises(ValueError):
        evaluate(Short(RANKINGS), test_set)


def test_every_document_is_indexed(test_set: QuerySet) -> None:
    retriever = FakeRetriever(RANKINGS)
    evaluate(retriever, test_set)
    assert len(retriever.indexed) == len(test_set.docs) == 12


def test_result_is_stamped_by_the_gate(result: dict) -> None:
    gate = check_gate(TINY, DOCS_PATH)
    assert result["stamp"] == gate.stamp
    assert result["stamp"].startswith("NOT A BENCHMARK RESULT")
    assert result["publishable"] is False


def test_result_records_the_corpus_hash(result: dict) -> None:
    assert result["corpus_sha256"] == hashlib.sha256(DOCS_PATH.read_bytes()).hexdigest()


def test_result_is_strict_json(result: dict) -> None:
    assert json.loads(json.dumps(result, allow_nan=False))["retriever"] == "fake"


def test_result_records_how_the_system_is_marked(test_set: QuerySet) -> None:
    retriever = FakeRetriever(RANKINGS)
    assert evaluate(retriever, test_set)["open_weight"] is False  # unknown means closed
    retriever.spec = {"open_weight": True, "baseline": False, "query_prompt": "query: "}
    outcome = evaluate(retriever, test_set)
    assert outcome["open_weight"] is True
    assert outcome["baseline"] is False
    assert outcome["spec"]["query_prompt"] == "query: "


def test_false_answer_rate_counts_top_scores_at_the_threshold(test_set: QuerySet) -> None:
    scores = {
        "mere ghar ki bijli kab wapas aayegi": 0.5,  # exactly at the threshold: answered
        "aaj shaam ko barish hogi kya": 0.2,
        "best biryani near me": 0.9,
        **{Q[query_id]: 0.8 for query_id in RANKINGS},
        Q["q4"]: 0.1,  # a right answer the threshold loses
    }
    outcome = evaluate(FakeRetriever(RANKINGS, scores), test_set, threshold=0.5)
    block = outcome["no_answer"]
    assert block["n"] == 3
    assert block["threshold"] == 0.5
    assert block["false_answer_rate"] == pytest.approx(2 / 3)
    assert block["ci_low"] <= block["false_answer_rate"] <= block["ci_high"]
    # q1 and q6 stay right and above the threshold, out of six queries.
    assert block["right_answers_kept"] == pytest.approx(2 / 6)


def test_no_threshold_means_no_false_answer_rate(test_set: QuerySet) -> None:
    block = evaluate(FakeRetriever(RANKINGS), test_set)["no_answer"]
    assert block == {"n": 3, "threshold": None}


def test_retriever_without_scores_has_no_false_answer_rate(test_set: QuerySet) -> None:
    block = evaluate(FakeRetriever(RANKINGS), test_set, threshold=0.5)["no_answer"]
    assert block == {"n": 3, "threshold": None}


def test_set_with_no_no_answer_file_has_no_block(test_set: QuerySet) -> None:
    answerable_only = replace(test_set, no_answer=[])
    assert evaluate(FakeRetriever(RANKINGS), answerable_only)["no_answer"] is None


def dev_retriever(rankings: dict, scores: dict) -> FakeRetriever:
    return FakeRetriever(rankings, {Q[query_id]: value for query_id, value in scores.items()})


def test_threshold_keeps_right_dev_answers_and_ignores_wrong_ones() -> None:
    dev = load_query_set(TINY, split="dev")
    wrong_q7 = {"q7": ["bank-card-en"], "q8": ["griev-file-en"]}
    assert fix_threshold(dev_retriever(wrong_q7, {"q7": 0.1, "q8": 0.6}), dev) == 0.6

    both_right = {"q7": ["air-delay-en"], "q8": ["griev-file-en"]}
    assert fix_threshold(dev_retriever(both_right, {"q7": 0.8, "q8": 0.6}), dev) == 0.6


def test_threshold_keep_rate_moves_the_cut() -> None:
    dev = load_query_set(TINY, split="dev")
    both_right = {"q7": ["air-delay-en"], "q8": ["griev-file-en"]}
    retriever = dev_retriever(both_right, {"q7": 0.8, "q8": 0.6})
    assert fix_threshold(retriever, dev, keep=0.4) == 0.8


def test_threshold_uses_only_dev_queries() -> None:
    dev = load_query_set(TINY, split="dev")
    retriever = dev_retriever({"q7": ["air-delay-en"], "q8": ["griev-file-en"]}, {"q7": 1, "q8": 1})
    fix_threshold(retriever, dev)
    assert retriever.asked_k == [1]


def test_threshold_is_never_fixed_on_test(test_set: QuerySet) -> None:
    with pytest.raises(ValueError, match="dev"):
        fix_threshold(FakeRetriever(RANKINGS), test_set)


def test_threshold_is_none_without_scores_or_right_answers() -> None:
    dev = load_query_set(TINY, split="dev")
    assert fix_threshold(FakeRetriever({"q7": ["air-delay-en"]}), dev) is None
    all_wrong = {"q7": ["bank-card-en"], "q8": ["bank-card-en"]}
    assert fix_threshold(dev_retriever(all_wrong, {"q7": 0.9, "q8": 0.9}), dev) is None


def test_save_result_uses_the_set_and_retriever_names(result: dict, tmp_path: Path) -> None:
    path = save_result(result, tmp_path)
    assert path == tmp_path / "tiny-test" / "fake.json"
    assert json.loads(path.read_text(encoding="utf-8"))["set"] == "tiny-test"


def test_save_result_refuses_nan(result: dict, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_result(result | {"overall": float("nan")}, tmp_path)


def test_run_spec_fixes_the_threshold_on_dev_and_saves(tmp_path: Path) -> None:
    path = run_spec(get_spec("bm25-char"), TINY, split="test", results_dir=tmp_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert path == tmp_path / "tiny-test" / "bm25-char.json"
    assert saved["open_weight"] is True
    assert saved["overall"]["n"] == 6
    assert saved["no_answer"]["threshold"] > 0
    assert "false_answer_rate" in saved["no_answer"]


def test_run_specs_stops_on_a_named_system_that_cannot_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        run_specs(TINY, ["text-embedding-3-small"], "test", tmp_path)


def test_run_specs_over_everything_skips_what_cannot_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from hinglish_search.eval import retrievers, runner

    keyword_only = [
        get_spec("bm25-word"),
        get_spec("text-embedding-3-small"),
        get_spec("translate-then-embeddinggemma-2"),
    ]
    monkeypatch.setattr(runner, "load_specs", lambda: keyword_only)
    monkeypatch.delenv(retrievers.OpenAIRetriever.key_variable, raising=False)
    written = run_specs(TINY, None, "test", tmp_path)
    assert [path.name for path in written] == ["bm25-word.json"]
    assert "text-embedding-3-small" in caplog.text
    assert "translate-then-embeddinggemma-2" in caplog.text
