import json

import pytest

from hinglish_search.gen import checks
from hinglish_search.gen.checks import (
    copying,
    find_problems,
    formality,
    length_summary,
    mean_spelling_distance,
    realism_report,
    script_shares,
    spelling_table,
    top_openings,
)
from hinglish_search.gen.config import load_config
from hinglish_search.proxy.style import build_reference
from hinglish_search.schema import Doc, TrainQuery

CONFIG = load_config()
LIMITS = CONFIG.limits


def doc(doc_id: str, lang: str, text: str) -> Doc:
    return Doc(
        doc_id=doc_id,
        source_id="s",
        domain="tax",
        lang=lang,
        title="Title",
        text=text,
        url="https://example.test",
        split="train",
    )


def row(text: str, doc_id: str = "en1") -> TrainQuery:
    return TrainQuery(text=text, doc_id=doc_id, style="casual", generator="g", prompt_version="v1")


DOCS = {
    "en1": doc("en1", "en", "You can reset the password from the login page of the portal."),
    "hi1": doc("hi1", "hi", "आप पोर्टल के लॉगिन पृष्ठ से पासवर्ड बदल सकते हैं।"),
}


def test_formality_counts_each_query_once_and_names_the_marker():
    result = formality(["kripya batayein mahoday", "kripya madad", "mera kaam"])
    assert result["share"] == pytest.approx(2 / 3)
    assert result["by_marker"] == {"kripya": 2, "mahoday": 1}


def test_formality_matches_whole_words_only():
    assert formality(["aaprapti"])["share"] == 0.0


def test_script_shares():
    shares = script_shares(["mera आधार", "आधार कार्ड", "plain latin", "more latin"])
    assert shares == {"mixed_script": 0.25, "any_devanagari": 0.5}


def test_length_summary():
    texts = ["ek", "ek do", "ek do teen", "a b c d e f g", " ".join(["x"] * 12)]
    summary = length_summary(texts)
    assert summary["median"] == 3
    assert summary["short_share"] == pytest.approx(0.6)
    assert summary["long_share"] == pytest.approx(0.2)


def test_length_summary_survives_a_single_row():
    assert length_summary(["ek do"])["median"] == 2


FAMILIES = {"nahi": {"nahi": 25, "nhi": 75}, "kab": {"kab": 50, "kb": 50}}


def test_matching_the_reference_scores_zero():
    table = spelling_table(["nhi nhi nhi nahi", "kab kb"] * 3, FAMILIES)
    assert table["nahi"]["distance"] == pytest.approx(0.0)
    assert table["kab"]["distance"] == pytest.approx(0.0)
    assert mean_spelling_distance(table) == pytest.approx(0.0)


def test_only_llm_spelling_scores_high():
    table = spelling_table(["nahi nahi nahi"] * 3, FAMILIES)
    assert table["nahi"]["distance"] == pytest.approx(0.75)


def test_a_rare_family_is_not_measured():
    assert spelling_table(["nahi kab kab kab kab kab"], FAMILIES).keys() == {"kab"}


def test_the_mean_distance_weights_by_frequency():
    table = {"a": {"tokens": 9, "distance": 0.0}, "b": {"tokens": 1, "distance": 1.0}}
    assert mean_spelling_distance(table) == pytest.approx(0.1)


def test_nothing_measurable_gives_no_distance():
    assert mean_spelling_distance({}) is None


def test_openings_are_counted_and_ranked():
    texts = ["bhai ne bola kuch", "bhai ne kaha aur", "mera kaam", "ek"]
    assert top_openings(texts)[:2] == [("bhai ne", 0.5), ("mera kaam", 0.25)]


def test_copying_measures_overlap_with_the_source():
    result = copying([row("password reset kaise kare")], DOCS)
    assert result["en"]["mean_overlap"] == pytest.approx(0.5)


def test_a_copied_phrase_is_caught_but_shared_terms_are_not():
    copied = copying([row("reset the password from yaha")], DOCS)["en"]
    assert copied["copied_phrase_share"] == 1.0
    terms = copying([row("password login portal reset")], DOCS)["en"]
    assert terms["mean_overlap"] == 1.0
    assert terms["copied_phrase_share"] == 0.0


def test_a_short_shared_run_is_not_a_copied_phrase():
    assert copying([row("reset the password kaise")], DOCS)["en"]["copied_phrase_share"] == 0.0


def test_copying_is_reported_by_document_language():
    rows = [row("password login", "en1"), row("password login", "hi1")]
    result = copying(rows, DOCS)
    assert result["en"]["mean_overlap"] == pytest.approx(1.0)
    assert result["hi"]["mean_overlap"] == pytest.approx(0.0)
    assert (result["en"]["queries"], result["hi"]["queries"]) == (1, 1)


def good_report() -> dict:
    return {
        "formality": {"share": 0.0, "by_marker": {}},
        "script": {"mixed_script": 0.05, "any_devanagari": 0.05},
        "question_mark_share": 0.03,
        "length": {"median": 7, "short_share": 0.1, "long_share": 0.25},
        "spelling_distance": 0.05,
        "openings": [("mera kaam", 0.01)],
        "copying": {
            "en": {"queries": 10, "mean_overlap": 0.2, "copied_phrase_share": 0.0},
            "hi": {"queries": 10, "mean_overlap": 0.0, "copied_phrase_share": 0.0},
        },
    }


def test_a_realistic_report_has_no_problems():
    assert find_problems(good_report(), LIMITS) == []


@pytest.mark.parametrize(
    ("path", "value", "name"),
    [
        (("formality", "share"), LIMITS.max_formal_share + 0.01, "formal share"),
        (("script", "mixed_script"), LIMITS.max_mixed_script_share + 0.01, "mixed-script"),
        (("question_mark_share",), LIMITS.max_question_mark_share + 0.01, "question-mark"),
        (("length", "median"), LIMITS.min_median_tokens - 1, "median tokens"),
        (("length", "median"), LIMITS.max_median_tokens + 1, "median tokens"),
        (("length", "short_share"), LIMITS.min_short_share - 0.01, "short share"),
        (("length", "short_share"), LIMITS.max_short_share + 0.01, "short share"),
        (("length", "long_share"), LIMITS.min_long_share - 0.01, "long share"),
        (("spelling_distance",), LIMITS.max_spelling_distance + 0.01, "spelling distance"),
        (("copying", "en", "mean_overlap"), LIMITS.max_mean_overlap + 0.01, "overlap (en)"),
        (("copying", "hi", "mean_overlap"), LIMITS.max_mean_overlap + 0.01, "overlap (hi)"),
        (("copying", "en", "copied_phrase_share"), LIMITS.max_copied_phrase_share + 0.01, "(en)"),
        (("copying", "hi", "copied_phrase_share"), LIMITS.max_copied_phrase_share + 0.01, "(hi)"),
    ],
)
def test_each_limit_is_enforced(path, value, name):
    report = good_report()
    target = report
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    problems = find_problems(report, LIMITS)
    assert len(problems) == 1
    assert name in problems[0]


def test_a_repeated_opening_is_a_problem():
    report = good_report() | {"openings": [("bhai ne", LIMITS.max_opening_share + 0.01)]}
    assert "'bhai ne'" in find_problems(report, LIMITS)[0]


def test_no_measurable_spelling_is_a_problem():
    report = good_report() | {"spelling_distance": None}
    assert "often enough" in find_problems(report, LIMITS)[0]


def test_no_rows_is_an_error():
    with pytest.raises(ValueError, match="no rows"):
        realism_report([], DOCS, CONFIG)


def built_reference(tmp_path):
    rows = [
        {"question": "refund nhi aaya", "ai_language": "hi-Latn"},
        {"question": "paisa nhi mila", "ai_language": "hi-Latn"},
        {"question": "khata nahi khula", "ai_language": "hi-Latn"},
    ]
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(build_reference(rows, {"name": "made up"})), encoding="utf-8")
    return path


def test_the_report_holds_every_number_and_the_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(checks, "REFERENCE_PATH", built_reference(tmp_path))
    report = realism_report([row("password nahi nahi nhi nhi nhi")], DOCS, CONFIG)
    assert set(report) == {
        "rows",
        "formality",
        "script",
        "question_mark_share",
        "length",
        "spelling",
        "spelling_distance",
        "copying",
        "openings",
        "reference",
        "style_report",
    }
    assert report["reference"]["median_tokens"] == 7


def test_the_report_carries_the_side_by_side_style_table(tmp_path, monkeypatch):
    monkeypatch.setattr(checks, "REFERENCE_PATH", built_reference(tmp_path))
    report = realism_report([row("nahi aaya")], DOCS, CONFIG)
    pair = report["style_report"]["chat_forms"]["nhi/nahi"]
    assert pair["texts"]["short_share"] == 0.0
    assert pair["reference"]["short_share"] == pytest.approx(2 / 3)


def test_the_report_still_works_before_the_style_reference_is_built(tmp_path, monkeypatch):
    monkeypatch.setattr(checks, "REFERENCE_PATH", tmp_path / "absent.json")
    report = realism_report([row("kuch bhi")], DOCS, CONFIG)
    assert report["style_report"] is None
    assert report["spelling"] is not None
