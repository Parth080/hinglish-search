from experiments.pilot.support_prepare import flags


def test_marks_refusal_and_questions_requesting_missing_information():
    assert "possible_refusal" in flags("I am unable to assist with that request.")
    assert "requests_information" in flags("Please provide me with more details.")
