from experiments.pilot.context_question_screen import flags


def test_flags_pronouns_and_explicit_passage_references():
    assert "possibly_unnamed_subject" in flags("When did she arrive?")
    assert "possibly_unnamed_subject" in flags("उसके जेट की कीमत कितनी थी?")
    assert "references_external_passage" in flags("What does the passage say?")
    assert "references_external_passage" in flags("इस अनुच्छेद के अनुसार कब हुआ?")


def test_does_not_flag_embedded_english_letter_sequences():
    assert "possibly_unnamed_subject" not in flags("Where is the theater?")
