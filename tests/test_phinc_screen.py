from experiments.pilot.phinc_screen import flags


def test_flags_ambiguous_time_and_personal_social_content():
    assert "ambiguous_kal_time" in flags("kal kya kar rahe ho?", "What did you do yesterday?")
    result = flags("mujhe #topic pasand hai", "I like #topic")
    assert {"no_obvious_question_cue", "first_person_context", "social_hashtag"}.issubset(result)


def test_identical_text_and_profanity_are_marked_for_review():
    assert "identical_source_and_translation" in flags("same text", "same text")
    assert "possible_profanity" in flags("ye chutyapa hai", "this is nonsense")
