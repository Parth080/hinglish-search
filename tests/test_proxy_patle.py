import hashlib
from pathlib import Path

import httpx
import pytest

from hinglish_search.corpus.fetch import PoliteClient
from hinglish_search.proxy import patle
from hinglish_search.proxy.patle import build_query_set, parse_records
from hinglish_search.schema import Query, read_jsonl

FIXTURES = Path(__file__).parent / "fixtures" / "proxy"


def fixture_records():
    english = parse_records((FIXTURES / "patle_en.jsonl").read_text(encoding="utf-8"), "en")
    romanized = parse_records(
        (FIXTURES / "patle_hi_rom.jsonl").read_text(encoding="utf-8"), "hi_rom"
    )
    return english, romanized


def built():
    english, romanized = fixture_records()
    return build_query_set(english, romanized, "2026-11-01")


def test_a_record_from_the_wrong_file_is_refused():
    line = (FIXTURES / "patle_en.jsonl").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="not a hi_rom record"):
        parse_records(line, "hi_rom")


def test_a_record_missing_a_field_is_refused():
    with pytest.raises(ValueError, match="line 1"):
        parse_records('{"record_id": "x", "condition": "en", "role": "canonical"}\n', "en")


def test_each_english_canonical_is_one_document():
    docs, _, _ = built()
    assert sorted(doc.text for doc in docs) == [
        "How can I change my login password?",
        "Where is my refund?",
    ]


def test_only_roman_paraphrases_become_queries():
    _, queries, _ = built()
    assert sorted(query.text for query in queries) == [
        "mera refund kab aayega",
        "mujhe naya password chahiye",
        "purana password bhool gaya",
    ]


def test_a_hard_negative_never_becomes_a_query():
    _, queries, _ = built()
    assert not any(query.text == "login password kaise badlu?" for query in queries)


def test_a_paraphrase_is_judged_against_its_own_intent():
    docs, queries, qrels = built()
    text_of = {doc.doc_id: doc.text for doc in docs}
    query_id = next(query.query_id for query in queries if query.text == "mera refund kab aayega")
    answers = [text_of[qrel.doc_id] for qrel in qrels if qrel.query_id == query_id]
    assert answers == ["Where is my refund?"]


def test_provenance_marks_this_as_llm_drafted():
    _, queries, _ = built()
    assert {query.provenance for query in queries} == {"llm-pilot"}


def test_documents_are_held_out_and_grouped():
    docs, _, _ = built()
    assert {doc.split for doc in docs} == {"heldout"}
    assert all(doc.group_id for doc in docs)
    assert {doc.domain for doc in docs} == {"account", "billing"}


def test_a_paraphrase_without_a_cached_entry_is_refused():
    english, romanized = fixture_records()
    canonicals = [record for record in english if "billing" not in record["record_id"]]
    with pytest.raises(ValueError, match="no canonical entry"):
        build_query_set(canonicals, romanized, "2026-11-01")


def serve_fixtures(request):
    if request.url.path == "/robots.txt":
        return httpx.Response(404)
    name = request.url.path.rsplit("/", 1)[1]
    return httpx.Response(200, content=(FIXTURES / f"patle_{name}").read_bytes())


@pytest.fixture
def pinned_to_fixtures(monkeypatch):
    for constant, name in (("ENGLISH_SHA256", "en"), ("ROMANIZED_SHA256", "hi_rom")):
        body = (FIXTURES / f"patle_{name}.jsonl").read_bytes()
        monkeypatch.setattr(patle, constant, hashlib.sha256(body).hexdigest())
    monkeypatch.setattr(patle, "EXPECTED_ROLES", {})
    monkeypatch.setattr(patle, "EXPECTED_COUNTS", {"documents": 2, "queries": 3, "judgments": 3})


def run_build(tmp_path):
    client = PoliteClient(
        cache_dir=tmp_path / "cache",
        delay_seconds=0,
        transport=httpx.MockTransport(serve_fixtures),
        sleep=lambda _: None,
    )
    with client:
        return patle.build(client, tmp_path / "proxy")


@pytest.mark.usefixtures("pinned_to_fixtures")
def test_build_writes_the_set(tmp_path):
    report = run_build(tmp_path)
    assert (report["documents"], report["queries"], report["judgments"]) == (2, 3, 3)
    queries = read_jsonl(tmp_path / "proxy" / "patle" / "queries.jsonl", Query)
    assert {query.provenance for query in queries} == {"llm-pilot"}


@pytest.mark.usefixtures("pinned_to_fixtures")
def test_a_changed_role_count_stops_the_build(tmp_path, monkeypatch):
    monkeypatch.setattr(patle, "EXPECTED_ROLES", {"paraphrase": 664})
    with pytest.raises(ValueError, match="counts moved"):
        run_build(tmp_path)
    assert not (tmp_path / "proxy").exists()
