from experiments.pilot.freshness_screen import needs_review


def test_flags_future_or_current_claims_without_judging_accuracy():
    assert needs_review("What is the navy constructing?", "The navy is constructing ships.")
    assert needs_review("What will happen?", "It will be operational in 2020.")
    assert not needs_review("When was it built?", "It was built in 1950.")
    assert needs_review("कौन सी इमारत?", "इमारत वर्तमान में निर्माणाधीन है।")
    assert needs_review("कब तक?", "2020 तक यह कार्यरत था।")
    assert not needs_review("यह कब बना?", "इसे 1950 में बनाया गया।")
