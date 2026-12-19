from experiments.pilot.recover_date_candidates import possible_date_sentence, question_flags


def test_marks_questions_that_depend_on_missing_context():
    assert "possibly_missing_subject" in question_flags("वे किस वर्ष फ़ेलथम चले गए?")
    assert "possibly_missing_subject" in question_flags("उसके जेट की कीमत कितनी थी?")
    assert "references_a_passage" in question_flags("इस अनुच्छेद के अनुसार स्थापना कब हुई?")
    assert not question_flags("वर्जिन ऑस्ट्रेलिया ने कब परिचालन शुरू किया?")


def test_finds_one_sentence_with_matching_year_in_either_digit_script():
    assert possible_date_sentence(
        "सेवाएं कब शुरू हुईं?", "इसने ३१ अगस्त २००० को सेवाएं शुरू कीं।", ["31 अगस्त 2000"]
    ) == "इसने ३१ अगस्त २००० को सेवाएं शुरू कीं।"


def test_rejects_ambiguous_or_non_temporal_matches():
    assert possible_date_sentence("यह घटना कब हुई?", "एक 2000 में। दूसरा 2000 में।", ["2000"]) is None
    assert possible_date_sentence("यह घटना कहाँ हुई?", "यह 2000 में हुआ।", ["2000"]) is None
    assert possible_date_sentence("यह घटना कब हुई?", "यह 2000 में हुआ।", ["2000 और 2001"]) is None
    assert possible_date_sentence("यह कब और कहाँ हुआ?", "यह 2000 में हुआ।", ["2000"]) is None
    assert possible_date_sentence("यह रिलीज कब हुई?", "2023 तक नहीं आई।", ["2023 तक नहीं आई"]) is None
    assert possible_date_sentence("किस शहर में यह कब हुआ?", "यह 2000 में हुआ।", ["2000"]) is None
    assert possible_date_sentence("यह घटना कब हुई?", "यह 12 मई 2000 को हुआ।", ["13 मई 2000"]) is None


def test_includes_prior_sentence_for_context_when_available():
    assert possible_date_sentence(
        "सेवाएं कब शुरू हुईं?", "यह एक एयरलाइन है। इसने 2000 में सेवाएं शुरू कीं।", ["2000"]
    ) == "यह एक एयरलाइन है। इसने 2000 में सेवाएं शुरू कीं।"
