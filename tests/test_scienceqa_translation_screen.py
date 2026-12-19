from experiments.pilot.scienceqa_translation_screen import flags


def test_flags_observed_body_part_and_comparison_changes():
    assert "possible_arms_as_weapons" in flags("Two arms and two legs", "दो हथियार और दो पैर")
    assert "possible_missing_comparison" in flags("No rain in over a week", "एक सप्ताह में बारिश नहीं")
    assert "possible_missing_comparison" not in flags(
        "No rain in over a week", "एक सप्ताह से अधिक बारिश नहीं"
    )


def test_flags_direction_and_context():
    assert "possible_missing_downhill_direction" in flags("Rode down the hill", "पहाड़ी पर सवार")
    assert "possible_missing_downhill_direction" not in flags(
        "Rode down the hill", "पहाड़ी से नीचे उतरा"
    )
    assert "may_require_question_context" in flags("Based on this information, what?", "क्या?")


def test_flags_observed_match_and_common_translation_risks():
    assert "possible_match_word_mistranslation" in flags("Lighting a match", "एक मैच प्रकाश करना")
    assert "possible_match_word_mistranslation" not in flags("Lighting a match", "माचिस जलाना")
    assert "possibly_awkward_common_translation" in flags("What is in common?", "क्या आम है?")
    assert "possible_color_change_as_bending" in flags("A banana turning brown", "केला भूरा मोड़ना")
    assert "possible_color_change_as_bending" in flags("A statue turning green", "मूर्ति हरी मोड़")


def test_flags_energy_as_rider_word_order():
    assert "possible_misattached_motion_clause" in flags(
        "The energy changed as Cara rode down the hill.", "ऊर्जा के रूप में कारा सवार हो गया।"
    )
    assert "possible_misattached_motion_clause" not in flags(
        "The energy changed as Cara rode down the hill.", "कारा के नीचे जाने पर ऊर्जा बदली।"
    )
