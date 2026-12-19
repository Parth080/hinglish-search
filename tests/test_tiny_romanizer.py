import pytest
from experiments.pilot import tiny_romanizer
from experiments.pilot.tiny_romanizer import romanize_text


def test_preserves_non_hindi_text_spacing_numbers_and_punctuation():
    mapping = {"क्या": "kya", "है": "hai"}
    result, flags = romanize_text("क्या AI २०२६ है।", mapping.get)
    assert result == "kya AI 2026 hai."
    assert flags == []


def test_never_silently_drops_unknown_words_and_flags_observed_ambiguity():
    result, flags = romanize_text("पैर और शब्द", {"पैर": "par", "और": "aur"}.get)
    assert result == "par aur शब्द"
    assert set(flags) == {"ambiguous_feet_spelling", "unconverted_word"}


def test_refuses_locally_held_sources_before_loading_model(tmp_path, monkeypatch):
    monkeypatch.setattr(tiny_romanizer, "held_source_ids", lambda rows: [rows[0]["source_id"]])
    with pytest.raises(ValueError, match="held source"):
        tiny_romanizer.run([{"source_id": "held", "question_hi": "क्या है?"}], tmp_path / "out.json")
