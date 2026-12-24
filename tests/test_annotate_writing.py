from concurrent.futures import ThreadPoolExecutor

import pytest

from hinglish_search.annotate.store import NotFound, Refused, StageError, Store
from hinglish_search.annotate.topics import TOPICS
from hinglish_search.annotate.writing import (
    AUTO_TAGS,
    LONG_MIN_TOKENS,
    MAX_QUERY_CHARS,
    SHORT_MAX_TOKENS,
    TAG_LABELS,
    add_query,
    auto_tags,
    check_text,
    clean_pseudonym,
    delete_query,
    edit_query,
    merge_tags,
    next_query_id,
    preview,
    progress,
    sign_in,
    writer_queries,
    writers_without_grant,
)
from hinglish_search.schema import QUERY_TAGS, Query
from hinglish_search.testset import NO_ANSWER_NAME, freeze_queries, validate_queries
from test_annotate_support import write_queries


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path)
    sign_in(store, "chai", grant=True)
    return store


def words(count: int) -> str:
    return " ".join(f"w{index}" for index in range(count))


def test_short_stops_at_three_tokens():
    assert "short" in auto_tags(words(SHORT_MAX_TOKENS))
    assert "short" not in auto_tags(words(SHORT_MAX_TOKENS + 1))


def test_long_starts_at_ten_tokens():
    assert "long" in auto_tags(words(LONG_MIN_TOKENS))
    assert "long" not in auto_tags(words(LONG_MIN_TOKENS - 1))


def test_mixed_script_needs_both_scripts():
    assert "mixed_script" in auto_tags("mera आधार update karna hai")
    assert "mixed_script" not in auto_tags("mera aadhaar update karna hai")


def test_every_tag_is_either_automatic_or_ticked():
    assert set(AUTO_TAGS) | set(TAG_LABELS) == set(QUERY_TAGS)
    assert not set(AUTO_TAGS) & set(TAG_LABELS)


def test_tag_labels_show_no_sample_text():
    # A sample here would become the spelling everyone copies.
    for label in TAG_LABELS.values():
        assert '"' not in label
        assert ":" not in label


def test_a_tick_cannot_set_or_clear_a_machine_tag():
    tags = merge_tags(words(5), ["short", "long", "mixed_script", "casual"])
    assert tags == ["casual"]
    assert merge_tags(words(2), []) == ["short"]


def test_tags_follow_the_schema_order():
    assert merge_tags(words(2), ["casual", "typo"]) == ["typo", "casual", "short"]


def test_an_unknown_tag_is_refused():
    with pytest.raises(Refused, match="Unknown tags"):
        merge_tags("mera paisa", ["vibes"])


def test_a_row_records_who_wrote_it_and_the_topic_domain(store):
    topic = next(item for item in TOPICS if item.domain == "air_travel")
    query = add_query(
        store, "Chai", "flight cancel ho gaya ab kya", ["roman_hindi"], topic.topic_id
    )
    assert query.provenance == "human"
    assert query.author == "chai"
    assert query.domain == "air_travel"
    assert query.tags == ["roman_hindi"]
    assert store.queries() == [query]


def test_a_writers_own_need_has_no_domain(store):
    assert add_query(store, "chai", "mera paisa kab aayega").domain is None


def test_a_made_up_topic_gives_no_domain(store):
    assert add_query(store, "chai", "mera paisa kab aayega", topic_id="invented").domain is None


def test_query_text_keeps_its_spelling_and_case(store):
    typed = "Mera refnd KB aayga??"
    assert add_query(store, "chai", f"  {typed}\n").text == typed


def test_line_breaks_become_spaces():
    assert check_text("mera paisa\r\n  kab aayega") == "mera paisa kab aayega"


def test_blank_text_is_refused():
    for text in ("", "   ", "?!", "\n"):
        with pytest.raises(Refused, match="Type a query"):
            check_text(text)


def test_a_paste_is_refused():
    with pytest.raises(Refused, match="longer than a search"):
        check_text("a" * (MAX_QUERY_CHARS + 1))
    assert check_text("a" * MAX_QUERY_CHARS)


def test_devanagari_alone_is_out_of_scope_but_mixed_is_fine():
    with pytest.raises(Refused, match="English letters"):
        check_text("मेरा पैसा कब आएगा")
    assert check_text("mera पैसा kab aayega")


@pytest.mark.parametrize(
    "text",
    [
        "mera number 9876543210 band hai",
        "mera number 98765 43210 band hai",
        "aadhaar 1234-5678-9012 galat hai",
        "account 123456789012345 band hai",
        "pan ABCDE1234F galat hai",
        "pan abcde1234f galat hai",
        "mail karo ram@example.com par",
        "upi ram@oksbi par paisa",
    ],
)
def test_real_personal_details_are_refused(text):
    with pytest.raises(Refused, match="published"):
        check_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "form 16 kaha milega",
        "ay 2023-24 ka return",
        "80c me 150000 tak chhut",
        "7 din me paisa wapas",
        "26as kaise dekhe",
    ],
)
def test_ordinary_numbers_are_fine(text):
    assert check_text(text) == text


def test_the_same_text_is_refused_however_it_is_spaced_or_cased(store):
    add_query(store, "chai", "mera paisa kab aayega")
    with pytest.raises(Refused, match="already in the set"):
        add_query(store, "chai", "  MERA  paisa KAB aayega ")
    assert len(store.queries()) == 1


def test_duplicates_are_checked_against_no_answer_queries_too(store):
    moved = add_query(store, "chai", "mera paisa kab aayega")
    store.replace("queries.jsonl", [])
    store.append(NO_ANSWER_NAME, moved)
    with pytest.raises(Refused, match="already in the set"):
        add_query(store, "chai", "mera paisa kab aayega")


def test_whatever_write_mode_accepts_also_passes_the_freeze(store):
    sign_in(store, "bala", grant=True)
    add_query(store, "chai", "mera paisa kab aayega")
    add_query(store, "bala", "paisa wapas kaise milega")
    assert validate_queries(store.queries()) == []
    assert freeze_queries("v1.0", store.directory)["n_queries"] == 2


def test_writing_needs_a_grant_first(tmp_path):
    store = Store(tmp_path)
    with pytest.raises(Refused, match="CC BY 4.0"):
        add_query(store, "chai", "mera paisa kab aayega")
    assert store.queries() == []


def test_sign_in_needs_the_grant_ticked(tmp_path):
    store = Store(tmp_path)
    with pytest.raises(Refused, match="CC BY 4.0"):
        sign_in(store, "chai", grant=False)
    assert store.granted() == set()


def test_a_returning_person_need_not_tick_again(store):
    assert sign_in(store, "CHAI", grant=False) == "chai"


@pytest.mark.parametrize("raw", ["Ram Kumar", "ram@example.com", "a", "", "x" * 25, "-chai", "चाय"])
def test_anything_like_a_real_identity_is_refused_as_a_pseudonym(raw):
    with pytest.raises(Refused, match="made-up word"):
        clean_pseudonym(raw)


def test_case_cannot_split_one_writer_into_two():
    assert clean_pseudonym(" Chai ") == clean_pseudonym("chai") == "chai"


def test_query_ids_grow_past_gaps_and_ignore_other_shapes():
    rows = [
        Query(query_id=item, text=item, provenance="human", author="chai")
        for item in ("q0002", "q0041", "pilot-9")
    ]
    assert next_query_id(rows) == "q0042"
    assert next_query_id([]) == "q0001"


def test_ids_continue_after_queries_moved_to_no_answer(store):
    moved = add_query(store, "chai", "mera paisa kab aayega")
    store.replace("queries.jsonl", [])
    store.append(NO_ANSWER_NAME, moved)
    assert add_query(store, "chai", "paisa wapas kaise milega").query_id == "q0002"


def test_rows_written_at_once_all_survive_with_their_own_ids(store):
    texts = [f"sawal number {index} ka jawab" for index in range(24)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda text: add_query(store, "chai", text), texts))
    rows = store.queries()
    assert sorted(row.text for row in rows) == sorted(texts)
    assert len({row.query_id for row in rows}) == len(texts)


def test_an_edit_recomputes_machine_tags_and_keeps_the_id(store):
    query = add_query(store, "chai", "paisa")
    assert "short" in query.tags
    edited = edit_query(store, "chai", query.query_id, words(11), ["typo"])
    assert edited.query_id == query.query_id
    assert edited.tags == ["typo", "long"]
    assert store.queries() == [edited]


def test_an_edit_may_keep_its_own_text_but_not_copy_another(store):
    first = add_query(store, "chai", "mera paisa kab aayega")
    add_query(store, "chai", "paisa wapas kaise milega")
    edit_query(store, "chai", first.query_id, "MERA paisa kab aayega")
    with pytest.raises(Refused, match="already in the set"):
        edit_query(store, "chai", first.query_id, "paisa wapas kaise milega")


def test_preview_refuses_what_saving_would_refuse(store):
    add_query(store, "chai", "mera paisa kab aayega")
    with pytest.raises(Refused, match="already in the set"):
        preview(store, "mera paisa kab aayega")
    assert preview(store, "paisa")["auto_tags"] == ["short"]


def test_preview_lets_an_edit_keep_its_own_text(store):
    query = add_query(store, "chai", "mera paisa kab aayega")
    assert preview(store, "mera paisa kab aayega", ignoring=query.query_id)


def test_writers_cannot_touch_each_others_rows(store):
    sign_in(store, "bala", grant=True)
    query = add_query(store, "chai", "mera paisa kab aayega")
    with pytest.raises(Refused, match="another writer"):
        edit_query(store, "bala", query.query_id, "badla hua sawal")
    with pytest.raises(Refused, match="another writer"):
        delete_query(store, "bala", query.query_id)
    assert store.queries() == [query]


def test_editing_a_missing_query_says_so(store):
    with pytest.raises(NotFound):
        edit_query(store, "chai", "q9999", "mera paisa")


def test_delete_removes_only_that_row(store):
    first = add_query(store, "chai", "mera paisa kab aayega")
    second = add_query(store, "chai", "paisa wapas kaise milega")
    delete_query(store, "chai", first.query_id)
    assert store.queries() == [second]


def test_the_freeze_ends_every_change(store):
    query = add_query(store, "chai", "mera paisa kab aayega")
    freeze_queries("v1.0", store.directory)
    before = store.path("queries.jsonl").read_bytes()

    for change in (
        lambda: add_query(store, "chai", "naya sawal"),
        lambda: edit_query(store, "chai", query.query_id, "badla hua sawal"),
        lambda: delete_query(store, "chai", query.query_id),
        lambda: preview(store, "naya sawal"),
    ):
        with pytest.raises(StageError, match="frozen"):
            change()
    assert store.path("queries.jsonl").read_bytes() == before


def test_writers_see_only_their_own_rows(store):
    sign_in(store, "bala", grant=True)
    add_query(store, "chai", "mera paisa kab aayega")
    add_query(store, "bala", "paisa wapas kaise milega")
    assert [query.text for query in writer_queries(store, "chai")] == ["mera paisa kab aayega"]


def test_progress_counts_by_writer_and_tag(store):
    write_queries(store, {"chai": ["paisa", "mera paisa kab aayega"], "bala": ["refund"]})
    report = progress(store)
    assert report["total"] == 3
    assert report["writers"][0] == {"writer": "chai", "queries": 2, "share": 2 / 3}
    assert report["writers"][1]["writer"] == "bala"
    assert report["tags"]["short"] == 2
    assert report["tags"]["typo"] == 0
    assert set(report["tags"]) == set(QUERY_TAGS)


def test_progress_starts_empty_without_failing(tmp_path):
    report = progress(Store(tmp_path))
    assert report["total"] == 0
    assert report["writers"] == []


def test_writers_without_a_grant_are_listed(store):
    store.append(
        "queries.jsonl", Query(query_id="q9", text="x", provenance="human", author="ghost")
    )
    assert writers_without_grant(store) == ["ghost"]
