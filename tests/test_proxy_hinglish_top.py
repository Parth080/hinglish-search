import filecmp
import hashlib
from pathlib import Path

import httpx
import pytest

from hinglish_search.corpus.fetch import PoliteClient
from hinglish_search.proxy import hinglish_top
from hinglish_search.proxy.hinglish_top import (
    COLUMNS,
    Row,
    build_query_set,
    low_overlap_subset,
    parse_tsv,
    token_overlap,
)
from hinglish_search.schema import Doc, Qrel, Query, doc_to_text, read_jsonl
from hinglish_search.testset import check_gate

FIXTURES = Path(__file__).parent / "fixtures" / "proxy"
HEADER = "\t".join(COLUMNS)


def fixture_rows():
    rows = []
    for name in ("train", "validation", "test"):
        rows += parse_tsv((FIXTURES / f"hinglish_top_{name}.tsv").read_text(encoding="utf-8"))
    return rows


def answers_of(query_id, qrels):
    return {qrel.doc_id for qrel in qrels if qrel.query_id == query_id}


def test_only_human_annotated_files_are_named():
    assert set(hinglish_top.FILES) == {"train", "validation", "test"}
    assert "/Dataset/Human%20Annotated%20Data" in hinglish_top.BASE_URL
    assert "Synthetic" not in hinglish_top.BASE_URL


def test_parse_keeps_quotes_as_plain_characters():
    line = 'say "hi" now\tbolo "hi" abhi\tp\tq\tmessaging'
    assert parse_tsv(f"{HEADER}\n{line}\n") == [
        Row(english='say "hi" now', hinglish='bolo "hi" abhi', domain="messaging")
    ]


def test_parse_rejects_a_changed_header():
    with pytest.raises(ValueError, match="expected header"):
        parse_tsv("english\thinglish\n")


def test_parse_rejects_a_short_row():
    with pytest.raises(ValueError, match="line 2"):
        parse_tsv(f"{HEADER}\nonly\ttwo\n")


def test_parse_rejects_a_blank_cell():
    with pytest.raises(ValueError, match="line 2"):
        parse_tsv(f"{HEADER}\nsay hi\t \tp\tq\tmessaging\n")


def test_sentences_differing_in_case_or_punctuation_are_one_document():
    docs, _, _ = build_query_set(fixture_rows(), "2026-11-01")
    music = [doc for doc in docs if "music" in doc.text.lower()]
    assert [doc.text for doc in music] == ["Pause the music please ."]


def test_a_repeated_pair_gives_one_judgment():
    rows = [Row("Stop the song", "gaana rok do", "music")] * 3
    _, queries, qrels = build_query_set(rows, "2026-11-01")
    assert (len(queries), len(qrels)) == (1, 1)


def test_one_hinglish_text_with_two_sources_is_one_query_with_two_answers():
    docs, queries, qrels = build_query_set(fixture_rows(), "2026-11-01")
    text_of = {doc.doc_id: doc.text for doc in docs}
    query = next(query for query in queries if query.text == "gaana rok do")
    assert {text_of[doc_id] for doc_id in answers_of(query.query_id, qrels)} == {
        "Pause the music please .",
        "Stop the song",
    }
    assert not any(query.text in ("Gaana  rok do!", "GAANA ROK DO") for query in queries)


def test_the_counts_follow_from_the_dedupe():
    docs, queries, qrels = build_query_set(fixture_rows(), "2026-11-01")
    assert (len(docs), len(queries), len(qrels)) == (6, 6, 7)


def test_each_query_is_judged_against_its_own_source():
    docs, queries, qrels = build_query_set(fixture_rows(), "2026-11-01")
    text_of = {doc.doc_id: doc.text for doc in docs}
    query = next(query for query in queries if query.text == "Pune me mausam kaisa hai")
    answers = answers_of(query.query_id, qrels)
    assert [text_of[doc_id] for doc_id in answers] == ["How is the weather in Pune"]


def test_near_duplicate_sentences_share_an_answer_group():
    docs, _, _ = build_query_set(fixture_rows(), "2026-11-01")
    reminders = [doc for doc in docs if doc.text.startswith("Remind me")]
    assert len(reminders) == 2
    assert reminders[0].group_id == reminders[1].group_id


def test_unrelated_sentences_keep_separate_groups():
    docs, _, _ = build_query_set(fixture_rows(), "2026-11-01")
    assert len({doc.group_id for doc in docs}) == len(docs) - 1


def test_documents_carry_the_agreed_fields():
    docs, _, _ = build_query_set(fixture_rows(), "2026-11-01")
    for doc in docs:
        assert (doc.source_id, doc.domain, doc.split, doc.lang) == (
            "hinglish_top",
            "assistant",
            "heldout",
            "en",
        )
        assert doc.retrieved_on == "2026-11-01"
        assert doc.url.endswith(f"#{doc.doc_id}")


def test_a_document_sentence_appears_once_in_its_indexed_text():
    docs, _, _ = build_query_set(fixture_rows(), "2026-11-01")
    assert all(doc_to_text(doc).count(doc.text) == 1 for doc in docs)


def test_every_query_is_human_parallel_and_split_for_dev_and_test():
    _, queries, _ = build_query_set(fixture_rows(), "2026-11-01")
    assert {query.provenance for query in queries} == {"human-parallel"}
    assert all(query.split in ("dev", "test") for query in queries)


def test_queries_sharing_an_answer_stay_on_one_side_of_the_split():
    _, queries, qrels = build_query_set(fixture_rows(), "2026-11-01")
    split_of = {query.query_id: query.split for query in queries}
    sides_per_doc: dict[str, set] = {}
    for qrel in qrels:
        sides_per_doc.setdefault(qrel.doc_id, set()).add(split_of[qrel.query_id])
    assert all(len(sides) == 1 for sides in sides_per_doc.values())


def test_overlap_is_a_share_of_the_query_tokens():
    assert token_overlap("Pune me mausam", "weather in pune") == pytest.approx(1 / 3)
    assert token_overlap("alarm alarm off", "alarm") == pytest.approx(1 / 2)


def make_doc(doc_id, text):
    return Doc(
        doc_id=doc_id,
        source_id="s",
        domain="assistant",
        lang="en",
        title=".",
        text=text,
        url=f"https://example.org#{doc_id}",
        group_id=doc_id,
        split="heldout",
    )


def make_query(query_id, text):
    return Query(query_id=query_id, text=text, provenance="human-parallel")


def test_exactly_a_quarter_overlap_counts_as_low():
    docs = [make_doc("d", "play the song")]
    queries = [make_query("q", "gaana song bajao yaar")]
    kept, kept_qrels = low_overlap_subset(docs, queries, [Qrel(query_id="q", doc_id="d")])
    assert [query.query_id for query in kept] == ["q"]
    assert [qrel.doc_id for qrel in kept_qrels] == ["d"]


def test_just_above_a_quarter_overlap_is_not_low():
    docs = [make_doc("d", "play the song")]
    queries = [make_query("q", "gaana song bajao")]
    assert low_overlap_subset(docs, queries, [Qrel(query_id="q", doc_id="d")]) == ([], [])


def test_a_query_is_judged_by_its_closest_answer():
    docs = [make_doc("far", "stop the track"), make_doc("near", "gaana song bajao yaar")]
    queries = [make_query("q", "gaana song bajao yaar")]
    qrels = [Qrel(query_id="q", doc_id="far"), Qrel(query_id="q", doc_id="near")]
    assert low_overlap_subset(docs, queries, qrels) == ([], [])


def serve_fixtures(requested):
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        requested.append(str(request.url))
        name = request.url.path.rsplit("/", 1)[1].removesuffix(".tsv")
        return httpx.Response(200, content=(FIXTURES / f"hinglish_top_{name}.tsv").read_bytes())

    return handler


@pytest.fixture
def pinned_to_fixtures(monkeypatch):
    files = {}
    for name, rows in (("train", 3), ("validation", 2), ("test", 3)):
        body = (FIXTURES / f"hinglish_top_{name}.tsv").read_bytes()
        files[name] = (hashlib.sha256(body).hexdigest(), rows)
    monkeypatch.setattr(hinglish_top, "FILES", files)
    monkeypatch.setattr(
        hinglish_top, "EXPECTED_COUNTS", {"documents": 6, "queries": 6, "judgments": 7}
    )
    monkeypatch.setattr(
        hinglish_top,
        "EXPECTED_LOW_OVERLAP_COUNTS",
        {"documents": 6, "queries": 4, "judgments": 5},
    )


def run_build(tmp_path, requested):
    client = PoliteClient(
        cache_dir=tmp_path / "cache",
        delay_seconds=0,
        transport=httpx.MockTransport(serve_fixtures(requested)),
        sleep=lambda _: None,
    )
    with client:
        return hinglish_top.build(client, tmp_path / "proxy")


@pytest.mark.usefixtures("pinned_to_fixtures")
def test_build_writes_both_sets_over_the_same_documents(tmp_path):
    report = run_build(tmp_path, [])
    full = tmp_path / "proxy" / "hinglish_top"
    low = tmp_path / "proxy" / "hinglish_top_low_overlap"
    assert filecmp.cmp(full / "docs.jsonl", low / "docs.jsonl", shallow=False)
    assert len(read_jsonl(full / "queries.jsonl", Query)) == report["queries"] == 6
    assert len(read_jsonl(full / "qrels.jsonl", Qrel)) == report["judgments"] == 7
    assert report["low_overlap_queries"] == len(read_jsonl(low / "queries.jsonl", Query)) == 4
    assert report["documents_with_a_near_duplicate"] == 2


@pytest.mark.usefixtures("pinned_to_fixtures")
def test_a_low_overlap_query_keeps_its_id_and_split(tmp_path):
    run_build(tmp_path, [])
    full = read_jsonl(tmp_path / "proxy" / "hinglish_top" / "queries.jsonl", Query)
    low = read_jsonl(tmp_path / "proxy" / "hinglish_top_low_overlap" / "queries.jsonl", Query)
    by_id = {query.query_id: query for query in full}
    assert all(by_id[query.query_id] == query for query in low)


@pytest.mark.usefixtures("pinned_to_fixtures")
def test_build_reads_only_the_human_files(tmp_path):
    requested: list[str] = []
    run_build(tmp_path, requested)
    assert len(requested) == 3
    assert all("Human%20Annotated%20Data" in url for url in requested)


@pytest.mark.usefixtures("pinned_to_fixtures")
def test_a_changed_row_count_stops_the_build(tmp_path, monkeypatch):
    files = dict(hinglish_top.FILES)
    files["train"] = (files["train"][0], 99)
    monkeypatch.setattr(hinglish_top, "FILES", files)
    with pytest.raises(ValueError, match="counts moved"):
        run_build(tmp_path, [])
    assert not (tmp_path / "proxy").exists()


@pytest.mark.usefixtures("pinned_to_fixtures")
def test_a_changed_dedupe_count_stops_the_build(tmp_path, monkeypatch):
    monkeypatch.setattr(
        hinglish_top, "EXPECTED_COUNTS", {"documents": 6, "queries": 7, "judgments": 7}
    )
    with pytest.raises(ValueError, match="counts moved"):
        run_build(tmp_path, [])
    assert not (tmp_path / "proxy").exists()


@pytest.mark.usefixtures("pinned_to_fixtures")
def test_the_gate_refuses_a_proxy_set(tmp_path):
    run_build(tmp_path, [])
    full = tmp_path / "proxy" / "hinglish_top"
    gate = check_gate(full, full / "docs.jsonl")
    assert not gate.publishable
    assert any("not written by people" in reason for reason in gate.reasons)
