import json
import re
from collections.abc import Sequence
from pathlib import Path

import matplotlib
import pytest
from matplotlib.text import Text

from hinglish_search.eval.querysets import load_query_set
from hinglish_search.eval.report import (
    CHART_NAME,
    REPORT_NAME,
    best_open_baseline,
    compare,
    headline_figure,
    is_benchmark,
    load_results,
    verdict_lines,
    write_report,
)
from hinglish_search.eval.retrievers import Retriever
from hinglish_search.eval.runner import evaluate, save_result
from hinglish_search.schema import Doc

TINY = Path(__file__).parent / "fixtures" / "eval" / "tiny"
NOT_BENCHMARK = "NOT A BENCHMARK RESULT: only 6 test queries, need 300; not frozen"
FROZEN = "Frozen human-written benchmark."
QUERY_IDS = [f"q{n}" for n in range(40)]


def block(value: float) -> dict:
    return {
        "n": 40,
        "unjudged_at_k": 0.25,
        **{
            metric: {"mean": value, "ci_low": max(value - 0.1, 0), "ci_high": min(value + 0.1, 1)}
            for metric in ("top1", "hit", "recall", "mrr", "ndcg")
        },
    }


def language(value: float) -> dict:
    return block(value) | {
        "per_query": {},
        "short_rankings": 3,
        "index_domains": {"grievance": 2, "tax": 9},
    }


def make_result(
    name: str,
    per_query: Sequence[float],
    stamp: str = NOT_BENCHMARK,
    open_weight: bool = True,
    baseline: bool = True,
    split: str = "test",
    corpus: str = "abc",
    headline_ids: Sequence[str] | None = None,
    **extra: object,
) -> dict:
    """A result with one score per query, in the shape ``evaluate`` writes."""
    rows = {
        query_id: {name: value for name in ("top1", "hit", "recall", "mrr", "ndcg")}
        for query_id, value in zip(QUERY_IDS, per_query, strict=True)
    }
    mean = sum(per_query) / len(per_query)
    return {
        "set": "demo",
        "split": split,
        "retriever": name,
        "spec": {},
        "open_weight": open_weight,
        "baseline": baseline,
        "stamp": stamp,
        "publishable": stamp == FROZEN,
        "corpus_sha256": corpus,
        "k": 10,
        "depth": 200,
        "truncated_documents": None,
        "overall": block(mean),
        "per_query": rows,
        "slices": {"tag": {}, "domain": {}, "doc_split": {}, "writer": {}},
        "headline": None
        if headline_ids is None
        else block(mean) | {"query_ids": list(headline_ids)},
        "language": {"en": language(mean), "hi": language(mean)},
        "no_answer": None,
    } | extra


ALWAYS_RIGHT = [1.0] * 40
ALWAYS_HALF = [0.5] * 40
MOSTLY_WRONG = [0.1] * 40
SAME_MEAN_AS_HALF = [1.0, 0.0] * 20


def write_all(tmp_path: Path, *results: dict) -> Path:
    for result in results:
        save_result(result, tmp_path)
    return tmp_path


def report_text(tmp_path: Path, *results: dict, model: str | None = "model") -> str:
    path = write_report("demo", model, write_all(tmp_path, *results))
    return path.read_text(encoding="utf-8")


def collapse(text: str) -> str:
    return " ".join(text.split())


def chart_text(results: list[dict], model: str | None = None, comparison=()) -> str:
    baseline = best_open_baseline(results, model)
    name = baseline["retriever"] if baseline else None
    figure = headline_figure(results, model, name, list(comparison))
    return collapse(" ".join(item.get_text() for item in figure.findobj(Text)))


class Fake(Retriever):
    def __init__(self, name: str) -> None:
        self.name = name
        self.spec = {"open_weight": True}

    def index(self, docs: Sequence[Doc]) -> None: ...

    def search(self, queries: Sequence[str], k: int) -> list[list[str]]:
        return [["tax-pan-hi", "griev-status-hi", "air-delay-en"] for _ in queries]


def test_a_real_evaluate_result_renders_end_to_end(tmp_path: Path) -> None:
    query_set = load_query_set(TINY, split="test")
    result = evaluate(Fake("system-a"), query_set)
    save_result(result, tmp_path)
    save_result(evaluate(Fake("system-b"), query_set), tmp_path)

    path = write_report("tiny-test", "system-a", tmp_path)

    assert path == tmp_path / "tiny-test" / REPORT_NAME
    assert (tmp_path / "tiny-test" / CHART_NAME).stat().st_size > 1000
    text = path.read_text(encoding="utf-8")
    assert result["stamp"] in text
    assert "### By tag" in text
    assert "### EN-only" in text
    assert "banking 1, grievance 2, tax 2" in text
    assert "## No-answer queries" in text


def test_a_stamped_result_is_never_called_a_benchmark(tmp_path: Path) -> None:
    text = report_text(tmp_path, make_result("model", ALWAYS_RIGHT))
    assert "Benchmark results" not in text
    assert text.startswith("# Not a benchmark")
    assert "make no claim" in text


def test_the_stamp_sits_on_every_score_table(tmp_path: Path) -> None:
    text = report_text(
        tmp_path, make_result("model", ALWAYS_RIGHT, headline_ids=QUERY_IDS), model=None
    )
    for section in ("## Scores", "### All queries in this set"):
        heading = text.index(section)
        table = text.index("| System", heading)
        assert NOT_BENCHMARK in text[heading:table]


def test_the_stamp_is_printed_on_the_chart() -> None:
    results = [make_result("model", ALWAYS_RIGHT)]
    assert NOT_BENCHMARK in chart_text(results)


def test_a_stamped_chart_is_never_titled_a_benchmark() -> None:
    text = chart_text([make_result("model", ALWAYS_RIGHT)])
    assert "Not a benchmark" in text
    assert "Benchmark results" not in text


def test_a_frozen_result_may_be_called_a_benchmark(tmp_path: Path) -> None:
    results = [make_result("model", ALWAYS_RIGHT, FROZEN)]
    assert is_benchmark(results[0])
    assert report_text(tmp_path, *results).startswith("# Benchmark results: demo")
    assert FROZEN in chart_text(results)


@pytest.mark.parametrize(("split", "scored"), [("dev", "dev split"), (None, "all queries")])
def test_only_the_test_split_of_a_frozen_set_is_a_benchmark(
    tmp_path: Path, split: str | None, scored: str
) -> None:
    results = [make_result("model", ALWAYS_RIGHT, FROZEN, split=split)]
    assert not is_benchmark(results[0])
    text = report_text(tmp_path, *results)
    assert text.startswith("# Not a benchmark")
    assert f"This run scored {scored}" in text
    assert f"This run scored {scored}" in chart_text(results)
    assert "Benchmark results" not in chart_text(results)


def test_model_beating_the_baseline_is_stated(tmp_path: Path) -> None:
    text = report_text(
        tmp_path,
        make_result("model", ALWAYS_RIGHT),
        make_result("baseline", ALWAYS_HALF),
    )
    assert "The model model beats the best open baseline, baseline, on every headline" in text
    assert "the interval excludes zero, so the model is better" in text


def test_the_comparison_says_how_the_baseline_was_chosen(tmp_path: Path) -> None:
    text = report_text(
        tmp_path,
        make_result("model", ALWAYS_RIGHT),
        make_result("baseline", ALWAYS_HALF),
    )
    section = text[text.index("## Model against the best open baseline") :]
    assert "API systems and our own trained models cannot be chosen" in section
    assert "paired bootstrap" in section


def test_a_tie_says_plainly_that_the_model_did_not_win(tmp_path: Path) -> None:
    text = report_text(
        tmp_path,
        make_result("model", SAME_MEAN_AS_HALF),
        make_result("baseline", ALWAYS_HALF),
    )
    assert "**The model model does not beat the best open baseline, baseline.**" in text
    assert "the interval includes zero" in text
    assert "beats the best" not in text


def test_a_higher_mean_with_an_interval_across_zero_is_not_a_win(tmp_path: Path) -> None:
    slightly_ahead = [1.0] * 21 + [0.0] * 19  # mean 0.525 against 0.5
    text = report_text(
        tmp_path,
        make_result("model", slightly_ahead),
        make_result("baseline", ALWAYS_HALF),
    )
    assert "**The model model does not beat the best open baseline, baseline.**" in text
    assert "MRR@10 +0.025" in text
    assert "the interval includes zero" in text


def test_a_clear_loss_says_plainly_that_the_model_is_worse(tmp_path: Path) -> None:
    text = report_text(
        tmp_path,
        make_result("model", MOSTLY_WRONG),
        make_result("baseline", ALWAYS_HALF),
    )
    assert "does not beat the best open baseline" in text
    assert "so the model is worse" in text


def test_mixed_outcomes_are_not_reported_as_a_win() -> None:
    model = make_result("model", ALWAYS_RIGHT)
    baseline = make_result("baseline", ALWAYS_HALF)
    for row in model["per_query"].values():
        row["top1"] = 0.5  # now level on R@1
    comparison = compare(model, baseline)
    lines = verdict_lines("model", "baseline", comparison, 10)
    assert "on some headline metrics only" in lines[0]


def test_the_chart_and_the_report_give_the_same_verdict_on_mixed_outcomes() -> None:
    model = make_result("model", ALWAYS_RIGHT)
    baseline = make_result("baseline", ALWAYS_HALF)
    for row in model["per_query"].values():
        row["ndcg"] = 0.5  # level on the one headline metric the chart does not draw
    text = chart_text([model, baseline], "model", compare(model, baseline))
    assert "on some headline metrics only" in text
    assert "on every headline metric" not in text


def test_the_chart_states_whether_the_interval_excludes_zero() -> None:
    model = make_result("model", ALWAYS_RIGHT)
    baseline = make_result("baseline", ALWAYS_HALF)
    comparison = compare(model, baseline)
    text = chart_text([model, baseline], "model", comparison)
    assert "MRR@10 +0.500" in text
    assert "R@1 +0.500" in text
    assert "the interval excludes zero" in text


def test_the_chart_says_so_when_the_model_does_not_win() -> None:
    model = make_result("model", SAME_MEAN_AS_HALF)
    baseline = make_result("baseline", ALWAYS_HALF)
    text = chart_text([model, baseline], "model", compare(model, baseline))
    assert "does not beat the best open baseline" in text
    assert "the interval includes zero" in text


def test_the_model_is_compared_with_the_best_open_system() -> None:
    results = [
        make_result("model", ALWAYS_RIGHT),
        make_result("weak", MOSTLY_WRONG),
        make_result("strong", ALWAYS_HALF),
    ]
    assert best_open_baseline(results, "model")["retriever"] == "strong"


def test_an_api_system_is_never_the_baseline_even_when_it_is_best() -> None:
    results = [
        make_result("model", ALWAYS_HALF),
        make_result("api", ALWAYS_RIGHT, open_weight=False),
        make_result("open", MOSTLY_WRONG),
    ]
    assert best_open_baseline(results, "model")["retriever"] == "open"


def test_a_sibling_trained_model_is_never_the_baseline() -> None:
    results = [
        make_result("model", ALWAYS_HALF),
        make_result("model-float", ALWAYS_RIGHT, baseline=False),
        make_result("open", MOSTLY_WRONG),
    ]
    assert best_open_baseline(results, "model")["retriever"] == "open"


def test_the_baseline_is_picked_on_the_headline_slice_when_there_is_one() -> None:
    held_out = QUERY_IDS[:4]
    strong_overall = make_result("strong-overall", ALWAYS_RIGHT, headline_ids=held_out)
    strong_held_out = make_result("strong-held-out", MOSTLY_WRONG, headline_ids=held_out)
    strong_overall["headline"]["mrr"]["mean"] = 0.2
    strong_held_out["headline"]["mrr"]["mean"] = 0.9
    chosen = best_open_baseline([strong_overall, strong_held_out], None)
    assert chosen["retriever"] == "strong-held-out"


def test_no_open_baseline_is_reported_not_faked(tmp_path: Path) -> None:
    text = report_text(
        tmp_path,
        make_result("model", ALWAYS_RIGHT),
        make_result("api", ALWAYS_HALF, open_weight=False),
    )
    assert "hold no open baseline" in text
    assert "## Model against the best open baseline" not in text


def test_no_model_named_compares_nothing(tmp_path: Path) -> None:
    text = report_text(tmp_path, make_result("system", ALWAYS_RIGHT), model=None)
    assert "No model was named" in text
    assert "## Model against the best open baseline" not in text


def test_an_unknown_model_name_stops_the_report(tmp_path: Path) -> None:
    write_all(tmp_path, make_result("system", ALWAYS_RIGHT))
    with pytest.raises(ValueError, match="no result for typo"):
        write_report("demo", "typo", tmp_path)


def test_comparison_pairs_queries_by_id_not_by_position() -> None:
    model = make_result("model", [1.0] * 20 + [0.0] * 20)
    baseline = make_result("baseline", [1.0] * 20 + [0.0] * 20)
    baseline["per_query"] = dict(reversed(baseline["per_query"].items()))
    for paired in compare(model, baseline):
        assert paired.mean_diff == 0.0
        assert (paired.ci_low, paired.ci_high) == (0.0, 0.0)


def test_comparison_covers_the_headline_queries_only() -> None:
    held_out = QUERY_IDS[:20]
    model = make_result("model", [1.0] * 20 + [0.0] * 20, headline_ids=held_out)
    baseline = make_result("baseline", [0.0] * 20 + [1.0] * 20, headline_ids=held_out)
    # Overall the two tie. On held-out queries the model always wins.
    assert all(paired.mean_diff == 1.0 for paired in compare(model, baseline))


def test_comparison_reads_means_from_the_scope_being_compared() -> None:
    held_out = QUERY_IDS[:20]
    model = make_result("model", ALWAYS_RIGHT, headline_ids=held_out)
    baseline = make_result("baseline", ALWAYS_HALF, headline_ids=held_out)
    model["headline"]["mrr"]["mean"] = 0.77
    assert compare(model, baseline)[0].model_mean == 0.77


def test_results_from_another_corpus_stop_the_report(tmp_path: Path) -> None:
    write_all(
        tmp_path,
        make_result("a", ALWAYS_RIGHT, corpus="old"),
        make_result("b", ALWAYS_HALF, corpus="new"),
    )
    with pytest.raises(ValueError, match="corpus_sha256"):
        write_report("demo", None, tmp_path)


def test_results_with_different_stamps_stop_the_report(tmp_path: Path) -> None:
    write_all(
        tmp_path,
        make_result("a", ALWAYS_RIGHT, FROZEN),
        make_result("b", ALWAYS_HALF, NOT_BENCHMARK),
    )
    with pytest.raises(ValueError, match="stamp"):
        write_report("demo", None, tmp_path)


def test_results_on_different_queries_stop_the_report(tmp_path: Path) -> None:
    other = make_result("b", ALWAYS_HALF)
    other["per_query"].pop("q0")
    write_all(tmp_path, make_result("a", ALWAYS_RIGHT), other)
    with pytest.raises(ValueError, match="different queries"):
        write_report("demo", None, tmp_path)


def test_an_empty_folder_stops_the_report(tmp_path: Path) -> None:
    (tmp_path / "demo").mkdir()
    with pytest.raises(FileNotFoundError):
        load_results(tmp_path / "demo")


def test_old_report_files_are_not_read_as_results(tmp_path: Path) -> None:
    results = (make_result("model", ALWAYS_RIGHT),)
    report_text(tmp_path, *results)
    assert len(load_results(tmp_path / "demo")) == 1
    report_text(tmp_path, *results)


def test_systems_are_ranked_best_first(tmp_path: Path) -> None:
    text = report_text(
        tmp_path,
        make_result("weak", MOSTLY_WRONG),
        make_result("strong", ALWAYS_RIGHT),
        model=None,
    )
    assert text.index("| strong |") < text.index("| weak |")


def test_table_marks_closed_weights_and_shows_unjudged(tmp_path: Path) -> None:
    text = report_text(tmp_path, make_result("api", ALWAYS_HALF, open_weight=False), model=None)
    row = next(line for line in text.splitlines() if line.startswith("| api |"))
    assert "| API |" in row
    assert "25.0%" in row


def test_hindi_numbers_come_with_their_domain_skew(tmp_path: Path) -> None:
    text = report_text(tmp_path, make_result("model", ALWAYS_RIGHT), model=None)
    hindi = text[text.index("### HI-only") :]
    assert "by domain: grievance 2, tax 9." in hindi
    assert "skew" in hindi


def test_short_rankings_are_disclosed(tmp_path: Path) -> None:
    text = report_text(tmp_path, make_result("model", ALWAYS_RIGHT), model=None)
    assert "Under 10 results" in text


def test_empty_language_view_renders(tmp_path: Path) -> None:
    result = make_result("model", ALWAYS_RIGHT)
    result["language"]["hi"] = {
        "n": 0,
        "per_query": {},
        "unjudged_at_k": None,
        "short_rankings": 0,
        "index_domains": {},
    }
    text = report_text(tmp_path, result, model=None)
    assert "by domain: none." in text


def test_domain_slices_are_labelled_directional(tmp_path: Path) -> None:
    result = make_result("model", ALWAYS_RIGHT)
    result["slices"]["domain"] = {"tax": block(0.5)}
    text = report_text(tmp_path, result, model=None)
    assert "directional only" in text
    assert "tax (n=40)" in text


def test_every_slice_kind_gets_a_table(tmp_path: Path) -> None:
    result = make_result("model", ALWAYS_RIGHT)
    result["slices"] = {
        "tag": {"casual": block(0.5)},
        "domain": {"tax": block(0.5)},
        "doc_split": {"seen": block(0.5), "heldout": block(0.25)},
        "writer": {"w1": block(0.75)},
    }
    text = report_text(tmp_path, result, model=None)
    for title in ("By tag", "By document split", "By writer"):
        assert f"### {title}" in text
    assert re.search(r"\| model \| 0\.250 \| 0\.500 \|", text)


def test_no_answer_section_reports_the_rate_and_what_it_cost(tmp_path: Path) -> None:
    result = make_result(
        "model",
        ALWAYS_RIGHT,
        no_answer={
            "n": 50,
            "threshold": 0.61,
            "false_answer_rate": 0.2,
            "ci_low": 0.1,
            "ci_high": 0.3,
            "right_answers_kept": 0.9,
        },
    )
    text = report_text(tmp_path, result, model=None)
    assert "50 queries the corpus cannot answer" in text
    assert "| model | 0.610 | 20.0% | 10.0% to 30.0% | 90.0% |" in text


def test_no_answer_section_shows_a_missing_threshold(tmp_path: Path) -> None:
    result = make_result("model", ALWAYS_RIGHT, no_answer={"n": 50, "threshold": None})
    text = report_text(tmp_path, result, model=None)
    assert "| model | no threshold | - | - | - |" in text


def test_truncated_documents_are_listed(tmp_path: Path) -> None:
    result = make_result(
        "minilm", ALWAYS_RIGHT, truncated_documents=412, spec={"max_seq_length": 128}
    )
    text = report_text(tmp_path, result, model=None)
    assert "minilm: 412 documents over its 128-token limit." in text


def test_nothing_truncated_means_no_section(tmp_path: Path) -> None:
    result = make_result("model", ALWAYS_RIGHT, truncated_documents=0)
    assert "Truncated" not in report_text(tmp_path, result, model=None)


def test_chart_lists_every_system_once_and_marks_api_ones() -> None:
    results = [
        make_result("model", ALWAYS_RIGHT),
        make_result("api", ALWAYS_HALF, open_weight=False),
    ]
    text = chart_text(results, "model")
    assert "api (API)" in text
    assert "MRR@10" in text
    assert "R@1" in text


def test_chart_draws_a_dot_and_an_interval_for_each_system() -> None:
    results = [make_result("a", ALWAYS_RIGHT), make_result("b", ALWAYS_HALF)]
    figure = headline_figure(results, None, "a", [])
    assert len(figure.axes) == 2
    # Two rows, each one interval line and one dot, in each panel.
    assert all(len(axes.get_lines()) == 4 for axes in figure.axes)
    interval = figure.axes[0].get_lines()[0]
    assert list(interval.get_xdata()) == pytest.approx([0.9, 1.0])


def test_chart_axes_share_one_scale() -> None:
    results = [make_result("a", ALWAYS_RIGHT), make_result("b", ALWAYS_HALF)]
    figure = headline_figure(results, None, "a", [])
    assert all(axes.get_xlim() == (0.0, 1.0) for axes in figure.axes)


def test_report_leaves_global_matplotlib_settings_alone(tmp_path: Path) -> None:
    before = dict(matplotlib.rcParams)
    report_text(tmp_path, make_result("model", ALWAYS_RIGHT), model=None)
    assert dict(matplotlib.rcParams) == before


def test_saved_results_round_trip_through_json(tmp_path: Path) -> None:
    path = save_result(make_result("model", ALWAYS_RIGHT), tmp_path)
    assert json.loads(path.read_text(encoding="utf-8"))["retriever"] == "model"
