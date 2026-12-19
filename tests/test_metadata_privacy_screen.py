from experiments.pilot.metadata_privacy_screen import matched_fields


def test_flags_identifiers_inside_nested_answers_without_flagging_provenance_url():
    assert matched_fields({"answer_spans": ["reach jane@example.com"]}) == ["answer_spans"]
    assert matched_fields({"choices": ["call 9876543210"]}) == ["choices"]
    assert matched_fields({"source_url": "https://example.org/source"}) == []


def test_safe_metadata_does_not_create_a_flag():
    assert matched_fields({"answer_spans": ["January 2020"], "title": "History"}) == []
