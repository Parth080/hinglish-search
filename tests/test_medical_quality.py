from experiments.pilot.medical_quality import check


def test_rejects_corrupted_child_word_and_missing_meaning():
    issues = check("What are the symptoms in children?", "bachode ke kya hota hai")
    assert "possible_profanity" in issues
    assert "missing_child_reference" in issues
    assert "missing_symptoms" in issues


def test_definition_cannot_turn_into_a_cause_question():
    assert "extra_cause" in check(
        "What is (are) Child Sexual Abuse ?", "Child Sexual Abuse ki wajah kya hai?"
    )


def test_risk_question_must_ask_who():
    assert "missing_who" in check(
        "Who is at risk for Childhood Craniopharyngioma?",
        "Children ke liye Childhood Craniopharyngioma mein risk kya hai?",
    )


def test_keeps_meaningful_words_and_numbers():
    assert (
        check(
            "What are the symptoms of 1q21.1 in children?", "1q21.1 me bachon ke lakshan kya hain"
        )
        == []
    )
    assert "missing_number" in check("What causes 1q21.1 syndrome?", "syndrome ka cause kya hai")
