from experiments.pilot.medical_prepare import first_sentences, shingles, url_key


def test_passage_uses_whole_sentences():
    assert (
        first_sentences("One sentence. Two sentence. Three sentence.", 27)
        == "One sentence. Two sentence."
    )
    assert first_sentences("x" * 50, 20) == ""


def test_normalized_source_and_passage_overlap():
    assert url_key("https://www.example.com/path/") == url_key("http://example.com/path")
    assert shingles("one two three four five six seven") == {"one two three four five six seven"}
