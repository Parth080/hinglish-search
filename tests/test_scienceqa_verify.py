from experiments.pilot.scienceqa_verify import matches_official, text_fingerprint


def test_requires_question_choices_answer_and_original_train_split():
    problem = {
        "question": "Q?",
        "choices": ["A", "B"],
        "answer": 1,
        "hint": "H",
        "image": None,
        "split": "train",
    }
    row = {
        "question_id": "0",
        "question_en": "Q?",
        "choices": "['A', 'B']",
        "answer": "1",
        "hint": "H",
        "image": "",
    }
    assert matches_official(row, problem, 0)
    assert not matches_official({**row, "answer": "0"}, problem, 0)
    assert not matches_official(row, {**problem, "split": "test"}, 0)
    assert not matches_official({**row, "image": "<PIL.Image>"}, problem, 0)
    assert text_fingerprint(problem) != text_fingerprint({**problem, "answer": 0})
