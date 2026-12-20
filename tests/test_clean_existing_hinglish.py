from experiments.pilot.clean_existing_hinglish import (
    extract,
    overlaps,
    pair_key,
    phonetic,
    possible_alignment_error,
    valid_text,
)
from experiments.pilot.match_and_screen import index_questions
from hinglish_search.text import normalize


def test_excludes_group_if_any_query_or_passage_hits_a_benchmark():
    question = "payment kaise kare"
    sets, index = index_questions([question])
    protected = ({normalize(question)}, {phonetic(question)}, {"protected passage"}, sets, index)
    assert overlaps(["different question", question], ["safe passage"], protected)
    assert overlaps(["different question"], ["protected passage"], protected)
    assert not overlaps(["unrelated lengthy query"], ["safe passage"], protected)


def test_extracts_only_human_hinglish_variants_and_rejects_private_text():
    row = {
        "English": "Open the account",
        "Hindi": "खाता खोलें",
        "Human-generated Hinglish": "['account kholo', 'खाता खोलें']",
        "WAC": "invented variant",
    }
    _, _, pairs = extract("hinge", row)
    assert pairs == [("account kholo", "Open the account")]
    row["Human-generated Hinglish"] = "['email me at user@example.com']"
    assert extract("hinge", row) is None


def test_pair_deduplication_is_whitespace_and_case_insensitive():
    assert pair_key("  Kya HAI  ", "Answer") == pair_key("kya hai", "answer")


def test_flags_obvious_parallel_mismatch_and_changed_numbers():
    assert possible_alignment_error(
        ["Opportunities in the public services were strictly limited."],
        "When it is said to them believe in that which was sent down.",
    )
    assert possible_alignment_error(["Bill 29 March 2008 ko publish hua"], "Bill on 27 March 2008")
    assert not possible_alignment_error(["account kholo"], "Open the account")


def test_rejects_single_brace_and_printf_placeholders():
    assert not valid_text("Delete {0} tasks")
    assert not valid_text("Send %s now")
    assert valid_text("There is a 5% discount")
