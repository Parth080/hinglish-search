from experiments.pilot.recover_normalized_candidates import possible_normalized_passage


def test_ignores_punctuation_spacing_and_digit_script():
    text = "विमान सेवा आरम्भ हुई। यह ३१ अगस्त, २००० को शुरू हुई।"
    assert possible_normalized_passage(text, ["31 अगस्त 2000"]) == text


def test_rejects_changed_answer_and_multiple_occurrences():
    assert possible_normalized_passage("घटना 31 अगस्त 2000 को हुई।", ["31 अगस्त 2001"]) is None
    assert possible_normalized_passage("रामपुर गांव आया। रामपुर गांव गया।", ["रामपुर गांव"]) is None
