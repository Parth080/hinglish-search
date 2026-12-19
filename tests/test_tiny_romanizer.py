import pytest
from experiments.pilot import tiny_romanizer
from experiments.pilot.tiny_romanizer import context_flags, name_flags, romanize_text


def test_preserves_non_hindi_text_spacing_numbers_and_punctuation():
    mapping = {"क्या": "kya", "है": "hai"}
    result, flags = romanize_text("क्या AI २०२६ है।", mapping.get)
    assert result == "kya AI 2026 hai."
    assert flags == []


def test_never_silently_drops_unknown_words_and_flags_observed_ambiguity():
    result, flags = romanize_text("पैर और शब्द", {"पैर": "par", "और": "aur"}.get)
    assert result == "pair aur शब्द"
    assert set(flags) == {"applied_known_word_override", "unconverted_word"}


def test_preserves_explicit_negation_even_if_model_returns_another_word():
    result, flags = romanize_text("नहीं", lambda word: "haan")
    assert result == "nahin"
    assert flags == ["applied_known_word_override"]


def test_refuses_locally_held_sources_before_loading_model(tmp_path, monkeypatch):
    monkeypatch.setattr(tiny_romanizer, "held_source_ids", lambda rows: [rows[0]["source_id"]])
    with pytest.raises(ValueError, match="held source"):
        tiny_romanizer.run([{"source_id": "held", "question_hi": "क्या है?"}], tmp_path / "out.json")


def test_refuses_oversized_context_before_loading_model(tmp_path):
    row = {"source_id": "1", "question_hi": "क्या?", "hint_en": "x" * 12001}
    with pytest.raises(ValueError, match="total size limit"):
        tiny_romanizer.run([row], tmp_path / "out.json")


def test_flags_name_spelling_changes_without_treating_question_words_as_names():
    assert name_flags(
        "Is it humid in New Orleans, Louisiana?", "new orlians, luisiana mein nami hai?"
    )
    assert not name_flags("Does Wanda like rain?", "wanda ko barish pasand hai?")
    assert not name_flags("Complete the sentence.\nMixing colors is fun.", "rang milana accha hai.")


def test_flags_source_context_that_is_not_in_the_romanized_question():
    row = {"source": "scienceqa_natural_science_train", "hint_en": "some context", "choices_en": ["a", "b"]}
    assert set(context_flags(row)) == {
        "source_hint_not_in_romanized_query",
        "source_choices_not_in_romanized_query",
    }
    assert context_flags({"source": "scienceqa_natural_science_train"}) == [
        "science_context_metadata_missing"
    ]
