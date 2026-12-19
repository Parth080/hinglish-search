from experiments.pilot.freshness_screen import needs_review


def test_flags_future_or_current_claims_without_judging_accuracy():
    assert needs_review("What is the navy constructing?", "The navy is constructing ships.")
    assert needs_review("What will happen?", "It will be operational in 2020.")
    assert not needs_review("When was it built?", "It was built in 1950.")
