from hinglish_search.text import (
    has_devanagari,
    is_mixed_script,
    normalize,
    phonetic_key,
    phonetic_tokens,
    tokenize,
)


def test_devanagari_words_stay_whole():
    # A plain \w+ would split these at the vowel signs.
    assert tokenize("आधार कार्ड") == ["आधार", "कार्ड"]
    assert tokenize("क्या मुझे रिफंड मिलेगा") == ["क्या", "मुझे", "रिफंड", "मिलेगा"]


def test_danda_is_punctuation():
    assert tokenize("यह सही है। अब क्या") == ["यह", "सही", "है", "अब", "क्या"]


def test_mixed_script_query_tokenizes_cleanly():
    assert tokenize("mera आधार update kaise kare?") == ["mera", "आधार", "update", "kaise", "kare"]


def test_normalize_folds_case_spacing_and_zero_width():
    assert normalize("  Mera   REFUND\n kab ") == "mera refund kab"
    assert normalize("कार्‍ड") == normalize("कार्ड")


def test_spelling_variants_share_a_key():
    assert len({phonetic_key(word) for word in ("kaise", "kese", "kaisey", "kaisay")}) == 1
    assert phonetic_key("aadhar") == phonetic_key("adhaar")
    assert phonetic_key("paisa") == phonetic_key("pesa")
    assert phonetic_key("refund") == phonetic_key("refnd")
    assert phonetic_key("kyun") == phonetic_key("kyon")
    assert phonetic_key("wapas") == phonetic_key("vapas")


def test_different_words_keep_different_keys():
    assert phonetic_key("refund") != phonetic_key("account")
    assert phonetic_key("kab") != phonetic_key("kya")
    assert phonetic_key("chalega") != phonetic_key("kalega")


def test_devanagari_tokens_pass_through_the_key():
    assert phonetic_key("आधार") == "आधार"


def test_phonetic_tokens_covers_every_word():
    assert phonetic_tokens("mera refund") == [phonetic_key("mera"), phonetic_key("refund")]


def test_script_detection():
    assert has_devanagari("आधार")
    assert not has_devanagari("aadhar")
    assert is_mixed_script("mera आधार")
    assert not is_mixed_script("आधार कार्ड")
    assert not is_mixed_script("aadhar card")
