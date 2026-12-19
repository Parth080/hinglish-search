from experiments.pilot.sentence_passages import passage


def test_whole_sentences_and_answer_preserved():
    text = "First sentence. The answer is here. Final sentence."
    result = passage(text, ["answer"], limit=26)
    assert result == "The answer is here."


def test_long_sentence_or_missing_answer_held_for_review():
    assert passage("a" * 1500, ["aaa"]) is None
    assert passage("One sentence.", ["missing"]) is None
