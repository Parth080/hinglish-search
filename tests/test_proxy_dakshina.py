import filecmp
import hashlib
from pathlib import Path

import httpx
import pytest

from hinglish_search.corpus.fetch import PoliteClient
from hinglish_search.proxy import dakshina_eval
from hinglish_search.proxy.common import write_query_set
from hinglish_search.proxy.dakshina_eval import (
    RangeTransport,
    _one_letter_apart,
    parse_aligned,
    parse_lexicon,
    respell,
    respell_queries,
    spelling_alternatives,
)
from hinglish_search.schema import Doc, Qrel, Query, read_jsonl

FIXTURES = Path(__file__).parent / "fixtures" / "proxy"
URL = "https://storage.example.org/data.tar"


def test_lexicon_rows_keep_word_form_and_count():
    assert parse_lexicon("कुछ\tkuch\t4\nकुछ\tkuchh\t3\n") == [
        ("कुछ", "kuch", 4),
        ("कुछ", "kuchh", 3),
    ]


def test_a_malformed_lexicon_row_is_refused():
    with pytest.raises(ValueError):
        parse_lexicon("कुछ\tkuch\n")


def test_aligned_pairs_are_counted_and_non_words_skipped():
    text = (FIXTURES / "dakshina_aligned.tsv").read_text(encoding="utf-8")
    assert sorted(parse_aligned(text)) == [
        ("कल", "kal", 1),
        ("कुछ", "kuch", 1),
        ("लोग", "log", 1),
        ("वाला", "vala", 2),
        ("वाला", "wala", 1),
    ]


def test_two_attested_spellings_of_one_word_are_alternatives():
    attested = [("कुछ", "kuch", 4), ("कुछ", "kuchh", 3)]
    assert spelling_alternatives(attested, set()) == {"kuch": "kuchh", "kuchh": "kuch"}


def test_a_spelling_seen_once_is_not_offered():
    attested = [("कुछ", "kuch", 4), ("कुछ", "kuchh", 1)]
    assert spelling_alternatives(attested, set()) == {"kuchh": "kuch"}


def test_attestations_add_up_across_files():
    attested = [("कुछ", "kuch", 4), ("कुछ", "kuchh", 1), ("कुछ", "kuchh", 1)]
    assert spelling_alternatives(attested, set())["kuch"] == "kuchh"


def test_a_form_belongs_to_the_word_it_most_often_writes():
    attested = [("क्या", "kya", 9), ("किया", "kya", 2), ("किया", "kiya", 9)]
    assert spelling_alternatives(attested, set()) == {}


def test_a_tie_between_readings_is_settled_the_same_way_every_time():
    attested = [("क", "kaam", 3), ("ख", "kaam", 3), ("क", "kam", 3), ("ख", "kaamm", 3)]
    assert spelling_alternatives(attested, set()) == spelling_alternatives(attested[::-1], set())


def test_english_words_are_never_swapped_out():
    attested = [("हम", "ham", 5), ("हम", "hum", 4)]
    assert "ham" not in spelling_alternatives(attested, {"ham"})


def test_english_words_are_never_swapped_in():
    attested = [("हम", "hum", 5), ("हम", "ham", 4)]
    assert spelling_alternatives(attested, {"ham"}) == {}


def test_spellings_two_letters_apart_are_not_alternatives():
    attested = [("करोड़", "karod", 5), ("करोड़", "kardo", 3)]
    assert spelling_alternatives(attested, set()) == {}


def test_a_final_silent_vowel_is_not_offered():
    attested = [("तक", "tak", 5), ("तक", "taka", 5)]
    assert spelling_alternatives(attested, set()) == {"taka": "tak"}


def test_spellings_that_do_not_sound_alike_are_not_alternatives():
    attested = [("कर", "kar", 5), ("कर", "kal", 3)]
    assert spelling_alternatives(attested, set()) == {}


def test_forms_with_marks_are_not_alternatives():
    attested = [("लिए", "liye", 5), ("लिए", "li'e", 5), ("लिए", "liyé", 5)]
    assert spelling_alternatives(attested, set()) == {}


def test_the_best_attested_alternative_wins():
    attested = [("वाला", "wala", 9), ("वाला", "vala", 3), ("वाला", "waala", 5)]
    assert spelling_alternatives(attested, set())["wala"] == "waala"


def test_an_exact_tie_between_alternatives_is_alphabetical():
    attested = [("वाला", "wala", 9), ("वाला", "waala", 3), ("वाला", "vala", 3)]
    assert spelling_alternatives(attested, set())["wala"] == "vala"
    assert spelling_alternatives(attested[::-1], set())["wala"] == "vala"


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("kuch", "kuchh", True),  # one added at the end
        ("paas", "pas", True),  # one dropped in the middle
        ("wala", "vala", True),  # one changed
        ("rha", "raha", True),
        ("kya", "kya", True),
        ("kardo", "karod", False),  # swapped letters are two edits
        ("subha", "shubh", False),
        ("phir", "fir", False),
        ("kuch", "kuchhh", False),  # two added
        ("abc", "axd", False),
    ],
)
def test_one_letter_apart(first, second, expected):
    assert _one_letter_apart(first, second) is expected
    assert _one_letter_apart(second, first) is expected


def test_respell_keeps_spacing_digits_and_punctuation():
    text = "kal  subah 7 baje , kuch batao?"
    assert respell(text, {"kuch": "kuchh"}) == "kal  subah 7 baje , kuchh batao?"


def test_respell_keeps_a_leading_capital():
    assert respell("Kuch batao", {"kuch": "kuchh"}) == "Kuchh batao"


def test_respell_swaps_whole_words_only():
    assert respell("8pm kuchhi kuch", {"pm": "pam", "kuch": "kuchh"}) == "8pm kuchhi kuchh"


def query(query_id, text, split="dev"):
    return Query(
        query_id=query_id,
        text=text,
        tags=["code_mixed"],
        provenance="human-parallel",
        split=split,
    )


def test_a_respelled_query_keeps_its_id_split_and_provenance():
    kept, stats = respell_queries([query("q1", "kuch batao", "test")], {"kuch": "kuchh"})
    assert kept[0].text == "kuchh batao"
    assert (kept[0].query_id, kept[0].split, kept[0].provenance) == (
        "q1",
        "test",
        "human-parallel",
    )
    assert kept[0].tags == ["code_mixed", "spelling_variant"]
    assert stats == {"unchanged": 0, "words_changed": 1}


def test_a_query_with_nothing_to_swap_is_left_out():
    kept, stats = respell_queries([query("q1", "alarm set karo")], {"kuch": "kuchh"})
    assert kept == []
    assert stats == {"unchanged": 1, "words_changed": 0}


def range_client_for(tmp_path, handler):
    return PoliteClient(
        cache_dir=tmp_path / "cache",
        delay_seconds=0,
        transport=RangeTransport(httpx.MockTransport(handler)),
        sleep=lambda _: None,
    )


def test_a_range_is_sent_as_a_header_and_never_in_the_url(tmp_path):
    seen = {}

    def handler(request):
        seen["range"] = request.headers.get("range")
        seen["path"] = request.url.raw_path
        return httpx.Response(206, content=b"part")

    with range_client_for(tmp_path, handler) as client:
        page = client.get(f"{URL}#bytes=10-13")
    assert seen == {"range": "bytes=10-13", "path": b"/data.tar"}
    assert (page.status, page.content) == (200, b"part")


def test_a_partial_reply_is_cached_per_range(tmp_path):
    calls = []

    def handler(request):
        calls.append(request.headers["range"])
        return httpx.Response(206, content=request.headers["range"].encode())

    with range_client_for(tmp_path, handler) as client:
        first = client.get(f"{URL}#bytes=0-1")
        again = client.get(f"{URL}#bytes=0-1")
        other = client.get(f"{URL}#bytes=2-3")
    assert calls == ["bytes=0-1", "bytes=2-3"]
    assert again.from_cache
    assert first.content != other.content


def test_a_server_ignoring_the_range_stops_the_fetch(tmp_path):
    def handler(request):
        return httpx.Response(200, content=b"the whole two gigabyte file")

    with (
        range_client_for(tmp_path, handler) as client,
        pytest.raises(ValueError, match="ignored the Range header"),
    ):
        client.get(f"{URL}#bytes=0-1")


def test_plain_requests_pass_through(tmp_path):
    def handler(request):
        assert "range" not in request.headers
        return httpx.Response(200, content=b"plain")

    with range_client_for(tmp_path, handler) as client:
        assert client.get(URL).content == b"plain"


def tar_serving(blob):
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        start, end = request.headers["range"].removeprefix("bytes=").split("-")
        return httpx.Response(206, content=blob[int(start) : int(end) + 1])

    return handler


@pytest.fixture
def parent_set(tmp_path):
    doc = Doc(
        doc_id="d1",
        source_id="hinglish_top",
        domain="assistant",
        lang="en",
        title=".",
        text="tell me something about the evening",
        url="https://example.org#d1",
        group_id="d1",
        split="heldout",
    )
    queries = [query("q1", "shaam ke baare me kuch batao"), query("q2", "alarm set karo", "test")]
    qrels = [Qrel(query_id="q1", doc_id="d1"), Qrel(query_id="q2", doc_id="d1")]
    write_query_set(
        tmp_path / "proxy" / "hinglish_top",
        [doc],
        queries,
        qrels,
        {"documents": 1, "queries": 2, "judgments": 2},
    )
    return tmp_path / "proxy"


def pin_fixture_tar(monkeypatch):
    lexicon = (FIXTURES / "dakshina_lexicon.tsv").read_bytes()
    aligned = (FIXTURES / "dakshina_aligned.tsv").read_bytes()
    lexicon_member = (0, len(lexicon), hashlib.sha256(lexicon).hexdigest())
    aligned_member = (len(lexicon), len(aligned), hashlib.sha256(aligned).hexdigest())
    monkeypatch.setattr(dakshina_eval, "LEXICON_FILES", (lexicon_member,))
    monkeypatch.setattr(dakshina_eval, "ALIGNED_FILE", aligned_member)
    monkeypatch.setattr(
        dakshina_eval, "EXPECTED_COUNTS", {"documents": 1, "queries": 1, "judgments": 1}
    )
    return lexicon + aligned


def test_build_writes_only_changed_queries_over_the_parent_documents(
    tmp_path, parent_set, monkeypatch
):
    blob = pin_fixture_tar(monkeypatch)
    with range_client_for(tmp_path, tar_serving(blob)) as client:
        report = dakshina_eval.build(client, parent_set)

    out = parent_set / "hinglish_top_respelled"
    queries = read_jsonl(out / "queries.jsonl", Query)
    assert [(item.query_id, item.text) for item in queries] == [
        ("q1", "sham ke baare me kuchh batao")
    ]
    assert [qrel.query_id for qrel in read_jsonl(out / "qrels.jsonl", Qrel)] == ["q1"]
    assert filecmp.cmp(
        out / "docs.jsonl", parent_set / "hinglish_top" / "docs.jsonl", shallow=False
    )
    assert report["unchanged"] == 1
    assert report["words_changed"] == 2


def test_a_changed_tar_stops_the_build(tmp_path, parent_set, monkeypatch):
    blob = pin_fixture_tar(monkeypatch)
    changed = tar_serving(blob.replace(b"kuch", b"koch"))
    with (
        range_client_for(tmp_path, changed) as client,
        pytest.raises(ValueError, match="expected sha256"),
    ):
        dakshina_eval.build(client, parent_set)
    assert not (parent_set / "hinglish_top_respelled").exists()
