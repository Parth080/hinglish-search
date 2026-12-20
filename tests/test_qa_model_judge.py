import pytest

from experiments.pilot.qa_model_judge import validate


def test_judge_requires_known_label_and_explanation():
    assert validate({'assessment': 'UNCERTAIN', 'reason': 'Missing subject'})['assessment'] == 'UNCERTAIN'
    with pytest.raises(ValueError):
        validate({'assessment': 'PASS', 'reason': 'Looks good'})
    with pytest.raises(ValueError):
        validate({'assessment': 'RELEVANT', 'reason': ''})
