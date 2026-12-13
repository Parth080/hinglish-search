from hinglish_search.hygiene import dedupe_training, filter_leaks, find_leaks
from hinglish_search.schema import TrainQuery


def row(text: str, doc_id: str = "d1") -> TrainQuery:
    return TrainQuery(
        text=text, doc_id=doc_id, style="casual", generator="test", prompt_version="v1"
    )


def reasons(train: list[str], test: list[str]) -> dict[str, str]:
    return {train[leak.train_index]: leak.reason for leak in find_leaks(train, test)}


def test_exact_match_after_normalizing():
    assert reasons(["Mera  REFUND kab aayega"], ["mera refund kab aayega"]) == {
        "Mera  REFUND kab aayega": "exact"
    }


def test_respelling_is_a_leak():
    train = ["mera refnd kab ayega"]
    assert reasons(train, ["mera refund kab aayega"]) == {train[0]: "phonetic"}


def test_reordered_words_are_a_leak():
    found = reasons(
        ["kab aayega mera refund bank me yaar"], ["mera refund bank me kab aayega yaar"]
    )
    assert list(found.values()) == ["token_overlap"]


def test_most_words_shared_is_a_leak():
    train = ["pan card ka naya address kaise update karein online mein abhi"]
    test = ["pan card ka naya address kaise update karein online mein"]
    assert len(find_leaks(train, test)) == 1


def test_small_edit_in_mixed_script_is_a_leak():
    assert len(find_leaks(["mera आधार update karna hai"], ["mera आधार update karna h"])) == 1


def test_joined_words_are_a_leak():
    # People type both forms, and token comparison alone cannot see it.
    train = ["mera pancard kho gaya hai"]
    assert reasons(train, ["mera pan card kho gaya hai"]) == {train[0]: "phonetic"}


def test_word_form_change_is_caught_by_character_similarity():
    # One word changes form, so neither the sound-alike key nor the token
    # overlap (6 of 8) catches it. Only the character check can.
    train = ["aadhaar card updation karna hai online abhi"]
    assert reasons(train, ["aadhaar card update karna hai online abhi"]) == {
        train[0]: "char_similarity"
    }


def test_same_topic_with_different_words_is_not_a_leak():
    # Training must be free to cover the same document in other words.
    train = ["income tax wapsi ka paisa account me nahi aaya"]
    test = ["mera refund kab aayega"]
    assert find_leaks(train, test) == []


def test_unrelated_queries_are_not_leaks():
    assert find_leaks(["gas cylinder subsidy nahi mili"], ["passport renew kaise kare"]) == []


def test_empty_inputs_are_safe():
    assert find_leaks([], ["a"]) == []
    assert find_leaks(["a"], []) == []


def test_each_training_row_is_reported_once():
    leaks = find_leaks(
        ["mera refund kab aayega"], ["mera refund kab aayega", "mera refnd kab ayega"]
    )
    assert len(leaks) == 1


def test_filter_keeps_only_clean_rows():
    rows = [row("mera refund kab aayega"), row("gas cylinder subsidy nahi mili")]
    kept, leaks = filter_leaks(rows, ["mera refund kab aayega"])
    assert [item.text for item in kept] == ["gas cylinder subsidy nahi mili"]
    assert len(leaks) == 1


def test_dedupe_keeps_spelling_variants():
    rows = [row("kaise kare"), row("kese kare"), row("Kaise  Kare")]
    kept, stats = dedupe_training(rows, {"d1": "g1"})
    assert [item.text for item in kept] == ["kaise kare", "kese kare"]
    assert stats == {"repeats": 1, "ambiguous": 0, "kept": 2}


def test_same_text_for_two_answers_is_dropped_everywhere():
    rows = [row("refund kaise milega", "d1"), row("refund kaise milega", "d2"), row("other", "d1")]
    kept, stats = dedupe_training(rows, {"d1": "g1", "d2": "g2"})
    assert [item.text for item in kept] == ["other"]
    assert stats["ambiguous"] == 2


def test_same_text_for_translations_counts_as_one_answer():
    rows = [row("refund kaise milega", "en"), row("refund kaise milega", "hi")]
    kept, stats = dedupe_training(rows, {"en": "g1", "hi": "g1"})
    assert len(kept) == 1
    assert stats == {"repeats": 1, "ambiguous": 0, "kept": 1}
