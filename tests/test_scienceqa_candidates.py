from experiments.pilot.scienceqa_candidates import (
    blocking_translation_flags,
    candidate,
    clean_question_hi,
    has_exact_protected_context,
    has_holdout_overlap,
    has_known_inconsistent_solution,
)

from hinglish_search.text import normalize


def test_text_science_candidate_requires_train_no_image_and_answer_in_solution():
    row = {"question_en": "What powers plants?", "question_hi": "पौधों को ऊर्जा क्या देती है?"}
    problem = {
        "split": "train",
        "image": None,
        "subject": "natural science",
        "topic": "biology",
        "category": "plants",
        "grade": "grade5",
        "question": row["question_en"],
        "choices": ["sunlight", "stone"],
        "answer": 0,
        "solution": "Plants use sunlight for energy.",
        "hint": "",
    }
    result = candidate(row, problem, set())
    assert result["training_approved"] is False
    assert (result["topic"], result["category"], result["grade"]) == ("biology", "plants", "grade5")
    assert candidate(row, {**problem, "image": "image.png"}, set()) is None
    assert candidate(row, {**problem, "split": "test"}, set()) is None
    assert candidate(row, problem, {normalize(row["question_en"])}) is None
    assert candidate(row, {**problem, "solution": "Plants use some energy."}, set()) is None
    visual_row = {**row, "question_en": "Which picture shows the plant?"}
    assert candidate(visual_row, {**problem, "question": visual_row["question_en"]}, set()) is None


def test_rejects_private_or_placeholder_text():
    row = {"question_en": "What powers plants?", "question_hi": "पौधों को ऊर्जा क्या देती है?"}
    problem = {
        "split": "train",
        "image": None,
        "subject": "natural science",
        "question": row["question_en"],
        "choices": ["sunlight", "stone"],
        "answer": 0,
        "solution": "Plants use sunlight; email jane@example.com.",
        "hint": "",
    }
    assert candidate(row, problem, set()) is None


def test_checks_science_holdout_hints_and_explanations():
    item = {
        "question_en": "A new question",
        "question_hi": "नया सवाल",
        "question_hi_source": "नया सवाल",
        "hint_en": "shared hint",
        "passage_en": "unique explanation",
    }
    assert has_holdout_overlap(item, {normalize("shared hint")})
    assert has_holdout_overlap(item, {normalize("unique explanation")})
    assert not has_holdout_overlap(item, {normalize("different text")})
    assert has_exact_protected_context(item, {normalize("shared hint")})
    assert has_exact_protected_context(item, {normalize("unique explanation")})
    assert not has_exact_protected_context(item, {normalize("different text")})


def test_clarifies_only_the_known_commonality_question():
    english = "What do these two changes have in common?\nExample"
    hindi = "इन दोनों परिवर्तनों में क्या आम है?\nउदाहरण"
    cleaned, changes = clean_question_hi(english, hindi)
    assert cleaned == "इन दोनों परिवर्तनों में क्या समानता है?\nउदाहरण"
    assert changes == ["clarify_commonality_question"]
    assert clean_question_hi("What fruit is this?", hindi) == (hindi, [])


def test_corrects_only_a_matching_color_change_pair():
    english = "What changed?\na piece of apple turning brown"
    hindi = "क्या बदला?\nसेब का एक टुकड़ा भूरा मोड़"
    cleaned, changes = clean_question_hi(english, hindi)
    assert cleaned == "क्या बदला?\nसेब के एक टुकड़े का भूरा होना"
    assert changes == ["correct_color_change_phrase"]
    assert clean_question_hi("What changed?\nturn a handle", hindi) == (hindi, [])


def test_corrects_matchstick_and_body_parts_only_for_exact_pairs():
    cleaned, changes = clean_question_hi("Lighting a match is a ().", "एक मैच प्रकाश करना एक () है।")
    assert cleaned == "माचिस जलाना एक () है।"
    assert changes == ["correct_matchstick_phrase"]
    cleaned, changes = clean_question_hi(
        "Karen has two arms and two legs.", "करेन के दो हथियार और दो पैर हैं।"
    )
    assert cleaned == "करेन के दो हाथ और दो पैर हैं।"
    assert changes == ["correct_body_part_phrase"]
    assert clean_question_hi("Karen carries weapons.", "करेन के दो हथियार और दो पैर हैं।")[1] == []


def test_corrects_known_process_without_changing_unrelated_text():
    cleaned, changes = clean_question_hi("baking a loaf of bread", "रोटी की एक पाव रोटी")
    assert cleaned == "एक पाव रोटी सेंकना"
    assert changes == ["correct_known_process_phrase"]
    assert clean_question_hi("selling bread", "रोटी की एक पाव रोटी")[1] == []
    assert clean_question_hi("a penny tarnishing", "एक पैसा कलंकित")[0] == "एक पेनी सिक्के का धूमिल होना"


def test_holds_known_freezing_contradiction():
    assert has_known_inconsistent_solution(
        "Water freezing into ice is a physical change. The water changes from solid to liquid."
    )
    assert not has_known_inconsistent_solution(
        "Water freezing into ice is a physical change. The water changes from liquid to solid."
    )


def test_holds_specific_translation_risks_but_not_context_alone():
    item = {
        "question_en": "The energy changed as Cara rode down the hill.",
        "question_hi": "ऊर्जा के रूप में कारा सवार हो गया।",
    }
    assert "possible_misattached_motion_clause" in blocking_translation_flags(item)
    context_only = {"question_en": "Based on this information, what?", "question_hi": "क्या?"}
    assert blocking_translation_flags(context_only) == []


def test_corrects_passage_and_humidity_only_for_known_wording():
    english = "Does this passage describe the weather or the climate?\nThe air was muggy and humid today where Bill lives."
    hindi = "क्या यह मार्ग मौसम या जलवायु का वर्णन करता है?\nहवा आज मग्गी और आर्द्र थी जहां बिल रहता है।"
    cleaned, changes = clean_question_hi(english, hindi)
    assert (
        cleaned
        == "क्या यह अनुच्छेद मौसम या जलवायु का वर्णन करता है?\nबिल जहाँ रहता है, वहाँ आज हवा उमस भरी और नम थी।"
    )
    assert changes == ["correct_passage_question", "correct_humidity_phrase"]
