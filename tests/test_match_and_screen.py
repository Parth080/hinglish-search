from experiments.pilot.match_and_screen import index_questions, match_passage, similar


def test_passage_contains_answer_and_bounds():
    text = "first " * 400 + "correct answer" + " last" * 400
    passage = match_passage(text, ["correct answer"], limit=100)
    assert "correct answer" in passage
    assert len(passage) <= 100
    assert match_passage(text, ["absent"], limit=100) is None


def test_reordered_benchmark_question_is_flagged():
    sets, index = index_questions(["mera refund bank mein kab aayega"])
    assert similar("bank mein mera refund kab aayega", sets, index)
    assert not similar("play songs by a singer", sets, index)
