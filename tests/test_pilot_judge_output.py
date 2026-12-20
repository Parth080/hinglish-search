import pytest

from experiments.pilot.medical_pilot_run import validate_judge_output


def test_judge_decision_must_be_explicit_and_explained():
    validate_judge_output({"hinglish": "PASS", "reason": "Same meaning"})
    validate_judge_output({"hinglish": "REJECT", "reason": "Meaning changed"})
    for invalid in (
        {"reason": "Looks fine"},
        {"hinglish": "MAYBE", "reason": "Unsure"},
        {"hinglish": "PASS", "reason": ""},
    ):
        with pytest.raises(ValueError):
            validate_judge_output(invalid)


def test_pause_marker_only_applies_to_translation_runner(tmp_path):
    from experiments.pilot.medical_pilot_run import translation_review_is_paused

    marker = tmp_path / 'pause-translation-review-v1'
    marker.touch()
    assert translation_review_is_paused(tmp_path / 'hinglish-local-review-123' / 'input.json', tmp_path)
    assert not translation_review_is_paused(tmp_path / 'independent-pilot' / 'input.json', tmp_path)
