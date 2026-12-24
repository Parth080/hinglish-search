import hashlib

import httpx
import pytest

from hinglish_search.corpus.fetch import PoliteClient
from hinglish_search.eval.querysets import load_query_set
from hinglish_search.proxy.common import fetch_verified, require_counts, write_query_set
from hinglish_search.schema import Doc, Qrel, Query

URL = "https://data.example.org/file.tsv"
BODY = b"some bytes"
BODY_SHA256 = hashlib.sha256(BODY).hexdigest()


def client_for(tmp_path, handler):
    return PoliteClient(
        cache_dir=tmp_path / "cache",
        delay_seconds=0,
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )


def serving(body, robots=None, status=200):
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text=robots) if robots else httpx.Response(404)
        return httpx.Response(status, content=body)

    return handler


def small_set():
    doc = Doc(
        doc_id="d1",
        source_id="s",
        domain="assistant",
        lang="en",
        title=".",
        text="pause the music",
        url="https://example.org#d1",
        group_id="d1",
        split="heldout",
    )
    query = Query(query_id="q1", text="gaana rok do", provenance="human-parallel", split="dev")
    return [doc], [query], [Qrel(query_id="q1", doc_id="d1")]


EXPECTED = {"documents": 1, "queries": 1, "judgments": 1}


def test_the_expected_bytes_come_back(tmp_path):
    with client_for(tmp_path, serving(BODY)) as client:
        assert fetch_verified(client, URL, BODY_SHA256).content == BODY


def test_changed_bytes_stop_the_build(tmp_path):
    with (
        client_for(tmp_path, serving(b"other bytes")) as client,
        pytest.raises(ValueError, match="expected sha256"),
    ):
        fetch_verified(client, URL, BODY_SHA256)


def test_a_missing_file_stops_the_build(tmp_path):
    with (
        client_for(tmp_path, serving(BODY, status=404)) as client,
        pytest.raises(ValueError, match="HTTP 404"),
    ):
        fetch_verified(client, URL, BODY_SHA256)


def test_robots_refusal_stops_the_build(tmp_path):
    handler = serving(BODY, robots="User-agent: *\nDisallow: /\n")
    with client_for(tmp_path, handler) as client, pytest.raises(PermissionError, match="robots"):
        fetch_verified(client, URL, BODY_SHA256)


def test_a_moved_count_names_what_moved():
    with pytest.raises(ValueError, match="'train'.*'expected': 3.*'actual': 2"):
        require_counts({"train": 2, "test": 5}, {"train": 3, "test": 5})


def test_a_missing_count_is_a_moved_count():
    with pytest.raises(ValueError, match="'actual': None"):
        require_counts({}, {"train": 3})


def test_a_written_set_loads_with_its_own_documents(tmp_path):
    docs, queries, qrels = small_set()
    counts = write_query_set(tmp_path / "set", docs, queries, qrels, EXPECTED)
    assert counts == EXPECTED
    loaded = load_query_set(tmp_path / "set", split="dev")
    assert [doc.doc_id for doc in loaded.docs] == ["d1"]
    assert loaded.judgments == {"q1": {"d1": 2}}


def test_a_broken_set_is_never_written(tmp_path):
    docs, queries, _ = small_set()
    dangling = [Qrel(query_id="q1", doc_id="nowhere")]
    with pytest.raises(ValueError, match="unknown document"):
        write_query_set(tmp_path / "set", docs, queries, dangling, EXPECTED)
    assert not (tmp_path / "set").exists()


def test_a_set_of_the_wrong_size_is_never_written(tmp_path):
    docs, queries, qrels = small_set()
    with pytest.raises(ValueError, match="counts moved"):
        write_query_set(tmp_path / "set", docs, queries, qrels, EXPECTED | {"queries": 2})
    assert not (tmp_path / "set").exists()
