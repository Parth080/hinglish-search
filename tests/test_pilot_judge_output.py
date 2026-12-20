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
