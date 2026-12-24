import hashlib
import json
import zipfile

import httpx
import pytest

from hinglish_search.corpus.fetch import PoliteClient
from hinglish_search.gen import xlit
from hinglish_search.gen.xlit import (
    build_variants,
    edit_distance,
    english_vocabulary,
    fetch_xlit,
    load_variants,
    read_words,
)
from hinglish_search.schema import Doc


def client_returning(cache_dir, content: bytes, status: int = 200) -> PoliteClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(status, content=content)

    return PoliteClient(
        cache_dir=cache_dir, transport=httpx.MockTransport(handler), sleep=lambda _: None
    )


def write_zip(path, splits: dict[str, dict[str, list[str]]]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for member, words in splits.items():
            archive.writestr(member, json.dumps(words, ensure_ascii=False))


def test_fetch_writes_the_reviewed_file(tmp_path, monkeypatch):
    content = b"zip bytes"
    monkeypatch.setattr(xlit, "XLIT_SHA256", hashlib.sha256(content).hexdigest())
    target = tmp_path / "external" / "xlit_hindi.zip"
    with client_returning(tmp_path / "cache", content) as client:
        assert fetch_xlit(client, target) == target
    assert target.read_bytes() == content


def test_fetch_refuses_a_file_that_changed(tmp_path):
    target = tmp_path / "xlit_hindi.zip"
    with (
        client_returning(tmp_path / "cache", b"something else") as client,
        pytest.raises(ValueError, match="expected sha256"),
    ):
        fetch_xlit(client, target)
    assert not target.exists()


def test_fetch_reports_a_failed_download(tmp_path):
    with (
        client_returning(tmp_path / "cache", b"gone", status=404) as client,
        pytest.raises(ValueError, match="HTTP 404"),
    ):
        fetch_xlit(client, tmp_path / "xlit_hindi.zip")


def test_fetch_does_not_download_twice(tmp_path):
    target = tmp_path / "xlit_hindi.zip"
    target.write_bytes(b"already here")

    def fail(_: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    transport = httpx.MockTransport(fail)
    with PoliteClient(cache_dir=tmp_path / "c", transport=transport) as client:
        assert fetch_xlit(client, target).read_bytes() == b"already here"


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("abc", "abc", 0),
        ("abc", "abd", 1),
        ("abc", "ab", 1),
        ("kitten", "sitting", 3),
        ("", "ab", 2),
    ],
)
def test_edit_distance(first, second, expected):
    assert edit_distance(first, second) == expected


def test_reading_merges_all_splits_and_lowercases(tmp_path):
    path = tmp_path / "xlit.zip"
    write_zip(
        path,
        {
            "HiEn_ann1_train.json": {"जानकारी": ["jankari", "Jaankari"]},
            "HiEn_ann1_valid.json": {"जानकारी": ["jaankaari"]},
            "HiEn_ann1_test.json": {"तरीके": ["tarike"]},
        },
    )
    assert read_words(path) == {
        "जानकारी": {"jankari", "jaankari", "jaankaari"},
        "तरीके": {"tarike"},
    }


def test_load_runs_the_filters(tmp_path):
    path = tmp_path / "xlit.zip"
    write_zip(
        path,
        {
            "HiEn_ann1_train.json": {"तरीके": ["tarike", "tareeke"]},
            "HiEn_ann1_valid.json": {},
            "HiEn_ann1_test.json": {},
        },
    )
    assert load_variants(path) == {"tareeke": ("tarike",), "tarike": ("tareeke",)}
    assert load_variants(path, {"tarike"}) == {"tareeke": ("tarike",)}


def test_near_spellings_of_one_word_map_to_each_other():
    assert build_variants({"तरीके": {"tarike", "tareeke"}}) == {
        "tareeke": ("tarike",),
        "tarike": ("tareeke",),
    }


def test_keys_ending_in_a_halant_are_dropped():
    # These are bad spellings of English words, and nobody types their forms.
    assert build_variants({"बोओक्स्": {"books", "boaks"}}) == {}


def test_a_form_claimed_by_two_words_is_never_used():
    # Swapping it could change what the query means.
    words = {"काम": {"kaam", "kaama"}, "कामा": {"kaam", "kaamaa"}}
    variants = build_variants(words)
    assert "kaam" not in variants
    assert all("kaam" not in near for near in variants.values())


def test_far_spellings_are_dropped():
    variants = build_variants({"जानकारी": {"jankari", "jaanakaaree", "jaankari"}})
    assert variants["jankari"] == ("jaankari",)
    assert "jaanakaaree" not in variants


def test_a_swap_keeps_the_first_letter():
    # Same consonants, so only the first-letter rule can stop this one.
    assert build_variants({"अथवा": {"athava", "uthava"}}) == {}


@pytest.mark.parametrize(
    ("form", "wrong"),
    [("padega", "padhega"), ("hoga", "honga"), ("mere", "menre"), ("denge", "dege")],
)
def test_a_changed_consonant_is_a_different_word(form, wrong):
    # Hinglish spelling varies in vowels. A new consonant can mean a new word:
    # "padega" is "will have to", "padhega" is "will read".
    assert build_variants({"शब्द": {form, wrong}}) == {}


@pytest.mark.parametrize(
    ("form", "good"),
    [("kharab", "kharaab"), ("rozgar", "rozgaar"), ("nuksan", "nuksaan"), ("shuru", "shooru")],
)
def test_a_changed_vowel_is_a_respelling(form, good):
    assert build_variants({"शब्द": {form, good}})[form] == (good,)


def test_english_words_are_never_rewritten():
    # Xlit romanizes the Devanagari spelling of loanwords, so "status" sits beside
    # "states" and "stetas". Nobody typing the English word types those.
    words = {"स्टेटस": {"status", "states"}, "खराब": {"kharab", "kharaab"}}
    variants = build_variants(words, english_words={"status"})
    assert "status" not in variants
    assert variants["kharab"] == ("kharaab",)


def test_english_vocabulary_comes_only_from_english_documents():
    def doc(lang: str, title: str, text: str) -> Doc:
        return Doc(
            doc_id=title, source_id="s", domain="tax", lang=lang, title=title, text=text,
            url="https://example.test",
        )  # fmt: skip

    words = english_vocabulary(
        [doc("en", "Check status", "Open the link."), doc("hi", "kharab", "नोट खराब")]
    )
    assert {"check", "status", "open", "link"} <= words
    assert "kharab" not in words
    assert "नोट" not in words


def test_short_forms_are_left_out():
    assert build_variants({"अथ": {"ath", "atha"}}) == {}


def test_forms_outside_ascii_are_left_out():
    # Both forms share their consonants, so only the ASCII rule can stop this pair.
    assert build_variants({"तरीके": {"tārike", "tāreeke"}}) == {}
