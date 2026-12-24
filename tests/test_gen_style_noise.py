import random
from collections import Counter

import pytest

from hinglish_search.gen.config import NoiseConfig, load_config
from hinglish_search.gen.style_noise import (
    TYPO_TAG,
    VARIANT_TAG,
    build_rules,
    noise_rows,
    noise_text,
)
from hinglish_search.schema import TrainQuery
from hinglish_search.text import tokenize

FAMILIES = {
    "nahi": {"nahi": 243, "nhi": 504, "nahin": 77},
    "hai": {"hai": 3668, "h": 1509, "he": 89},
    "kab": {"kab": 751, "kb": 341},
    "phir": {"phir": 23, "fir": 42},
}
TARGET_ONLY = ["h", "he", "kb", "fir"]


def config(**overrides) -> NoiseConfig:
    fields = {
        "seed": 13,
        "xlit_swap_rate": 0.0,
        "typo_rate": 0.0,
        "question_mark_keep_rate": 1.0,
        "families": FAMILIES,
        "target_only": TARGET_ONLY,
    }
    return NoiseConfig(**(fields | overrides))


def rules_with(variants=None, **overrides):
    return build_rules(config(**overrides), variants or {})


def row(text: str, doc_id: str = "d1", style: str = "casual") -> TrainQuery:
    return TrainQuery(text=text, doc_id=doc_id, style=style, generator="g", prompt_version="v1")


def distinct_rows(template: str, count: int) -> list[TrainQuery]:
    return [row(template, doc_id=f"d{index}") for index in range(count)]


def text_of(text: str, rules, seed: int = 1) -> str:
    return noise_text(text, rules, random.Random(seed))[0]


def shares(rows: list[TrainQuery]) -> Counter:
    return Counter(token for item in rows for token in tokenize(item.text))


def test_spellings_converge_on_the_reference():
    noised = noise_rows(distinct_rows("refund nahi aaya hai kab aayega", 6000), rules_with())
    tokens = shares(noised)
    assert tokens["nhi"] / 6000 == pytest.approx(504 / 824, abs=0.03)
    assert tokens["nahi"] / 6000 == pytest.approx(243 / 824, abs=0.03)
    assert tokens["h"] / 6000 == pytest.approx(1509 / 5266, abs=0.03)
    assert tokens["kb"] / 6000 == pytest.approx(341 / 1092, abs=0.03)


def test_the_table_does_not_depend_on_what_the_llm_wrote():
    # A model that writes "nhi" must not push the output past the reference.
    noised = noise_rows(distinct_rows("refund nhi aaya", 6000), rules_with())
    assert shares(noised)["nhi"] / 6000 == pytest.approx(504 / 824, abs=0.03)


def test_target_only_forms_are_produced_but_never_rewritten():
    # "fir" here is a police report, and it must never become "phir".
    noised = noise_rows(distinct_rows("fir kaise likhwaye", 200), rules_with())
    assert {item.text for item in noised} == {"fir kaise likhwaye"}

    produced = noise_rows(distinct_rows("phir aana", 200), rules_with())
    assert "fir" in shares(produced)


def test_a_form_in_two_families_is_a_config_error():
    families = {"a": {"same": 1, "x": 1}, "b": {"same": 1, "y": 1}}
    with pytest.raises(ValueError, match="same is in two families"):
        rules_with(families=families)


def test_acronyms_are_never_touched():
    rules = rules_with()
    for seed in range(50):
        assert text_of("KAB PAN ITR", rules, seed) == "KAB PAN ITR"


def test_devanagari_is_never_touched():
    rules = rules_with()
    for seed in range(50):
        assert "आधार" in text_of("mera आधार kab", rules, seed)


def test_capitalised_words_stay_capitalised():
    rules = rules_with()
    outputs = {text_of("Nahi aaya", rules, seed) for seed in range(100)}
    assert outputs == {"Nahi aaya", "Nhi aaya", "Nahin aaya"}


def test_punctuation_and_spacing_survive():
    outputs = {text_of("kab, nahi?  ok", rules_with(), seed) for seed in range(40)}
    assert "kb, nhi?  ok" in outputs


def test_output_is_deterministic_across_calls():
    rows = distinct_rows("refund nahi aaya hai", 200)
    assert noise_rows(rows, rules_with()) == noise_rows(rows, rules_with())


def test_a_row_does_not_depend_on_its_neighbours():
    # Adding documents later must leave earlier noised rows unchanged.
    rows = distinct_rows("refund nahi aaya hai", 50)
    reversed_output = noise_rows(list(reversed(rows)), rules_with())
    assert noise_rows(rows, rules_with()) == list(reversed(reversed_output))

    alone = noise_rows(rows[7:8], rules_with())
    assert alone[0] == noise_rows(rows, rules_with())[7]


def test_the_seed_changes_the_output():
    rows = distinct_rows("refund nahi aaya hai", 200)
    assert noise_rows(rows, rules_with(seed=1)) != noise_rows(rows, rules_with(seed=2))


def test_identical_text_on_two_documents_can_differ():
    outputs = {item.text for item in noise_rows(distinct_rows("nahi", 100), rules_with())}
    assert len(outputs) > 1


def test_one_row_comes_out_for_each_row_in():
    rows = distinct_rows("koi badlav nahi", 25)
    noised = noise_rows(rows, rules_with())
    assert len(noised) == 25
    assert [item.doc_id for item in noised] == [item.doc_id for item in rows]


def test_rows_keep_their_generator_and_prompt_version():
    noised = noise_rows(distinct_rows("nahi", 5), rules_with())
    assert {(item.generator, item.prompt_version) for item in noised} == {("g", "v1")}


def test_changed_rows_say_so_in_their_style():
    noised = noise_rows(
        [row("nahi", doc_id=f"d{i}", style="short") for i in range(60)], rules_with()
    )
    for item in noised:
        expected = "short" if item.text == "nahi" else f"short+{VARIANT_TAG}"
        assert item.style == expected


def test_an_unchanged_row_passes_through():
    original = row("gym ka khata")
    assert noise_rows([original], rules_with()) == [original]


XLIT = {"tarike": ("tareeke", "tarikey")}


def test_xlit_swaps_only_attested_spellings():
    rules = rules_with(XLIT, xlit_swap_rate=1.0)
    outputs = {text_of("naye tarike", rules, seed) for seed in range(40)}
    assert outputs == {"naye tareeke", "naye tarikey"}


def test_xlit_rate_zero_changes_nothing():
    rules = rules_with(XLIT, xlit_swap_rate=0.0)
    assert {text_of("naye tarike", rules, seed) for seed in range(40)} == {"naye tarike"}


def test_xlit_rate_is_honoured():
    rules = rules_with(XLIT, xlit_swap_rate=0.3)
    noised = noise_rows(distinct_rows("tarike", 3000), rules)
    changed = sum(item.text != "tarike" for item in noised) / 3000
    assert changed == pytest.approx(0.3, abs=0.03)


def test_family_words_do_not_also_go_through_xlit():
    # The family table is the calibration. A second change would break it.
    rules = rules_with({"nahi": ("nayi",)}, xlit_swap_rate=1.0)
    assert "nayi" not in {text_of("nahi", rules, seed) for seed in range(60)}


def typos(text: str, count: int = 300) -> set[str]:
    rules = rules_with(typo_rate=1.0)
    return {text_of(text, rules, seed) for seed in range(count)}


def test_a_typo_is_a_single_small_slip():
    from hinglish_search.gen.xlit import edit_distance

    outputs = typos("gym membership")
    assert len(outputs) > 10
    for text in outputs:
        assert edit_distance("gym membership", text) <= 2  # a swap counts as two edits


def test_a_typo_spares_the_first_letter():
    assert all(text.split()[1].startswith("m") for text in typos("gym membership"))


def test_every_kind_of_slip_occurs():
    outputs = typos("membership", 400)
    assert any(len(text) == 9 for text in outputs), "drop"
    assert any(len(text) == 11 for text in outputs), "double"
    same_length = [text for text in outputs if len(text) == 10]
    assert any(Counter(text) == Counter("membership") for text in same_length), "swap"
    assert any(Counter(text) != Counter("membership") for text in same_length), "neighbour"


def test_short_words_and_acronyms_get_no_typo():
    assert typos("gym PAN ITR kab") == {"gym PAN ITR kab", "gym PAN ITR kb"}


def test_long_acronyms_and_capitalised_names_get_no_typo():
    assert typos("CPGRAMS Delhi") == {"CPGRAMS Delhi"}


def test_devanagari_gets_no_typo():
    assert typos("आधारकार्ड") == {"आधारकार्ड"}


def test_typo_rate_is_honoured_and_tagged():
    rules = rules_with(typo_rate=0.05)
    noised = noise_rows(distinct_rows("membership", 4000), rules)
    tagged = sum(item.style.endswith(TYPO_TAG) for item in noised)
    assert tagged / 4000 == pytest.approx(0.05, abs=0.012)
    changed = sum(item.text != "membership" for item in noised)
    assert changed == tagged


def test_question_marks_thin_out_to_the_keep_rate():
    rules = rules_with(question_mark_keep_rate=0.1)
    noised = noise_rows(distinct_rows("gym band hai kya?", 3000), rules)
    kept = sum(item.text.endswith("?") for item in noised) / 3000
    assert kept == pytest.approx(0.1, abs=0.02)


def test_dropping_a_question_mark_is_not_a_spelling_change():
    rules = rules_with(question_mark_keep_rate=0.0)
    item = noise_rows([row("gym band?")], rules)[0]
    assert item.text == "gym band"
    assert item.style == "casual"


def test_the_shipped_config_builds():
    rules = build_rules(load_config().style_noise, {})
    assert "nahi" in rules.spellings
    assert "fir" not in rules.spellings
