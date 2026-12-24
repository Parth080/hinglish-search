import re

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from hinglish_search.annotate.app import create_app
from hinglish_search.annotate.store import Store
from hinglish_search.annotate.writing import add_query, sign_in
from hinglish_search.schema import write_jsonl
from hinglish_search.testset import freeze_judgments, freeze_queries
from test_annotate_support import LEAK_MARK, judging_set, make_doc

POOL = {"mera paisa kab aayega": ["d1", "d2"], "flight cancel ho gayi": ["d2", "d3"]}


@pytest.fixture
def writing(tmp_path):
    """The app while queries are still being written, with a corpus on disk."""
    docs_path = tmp_path / "docs.jsonl"
    write_jsonl(docs_path, [make_doc("d1", title=f"Title with {LEAK_MARK}")])
    store = Store(tmp_path / "set")
    client = TestClient(create_app(store.directory, docs_path))
    assert client.post("/api/people", json={"pseudonym": "chai", "grant": True}).status_code == 200
    return client, store


@pytest.fixture
def judging(tmp_path):
    """The app once queries are frozen and pooled."""
    built = judging_set(tmp_path, POOL)
    return TestClient(create_app(built.store.directory, built.docs_path)), built


def add(client, text="mera paisa kab aayega", tags=(), topic_id=None, writer="chai"):
    return client.post(
        "/api/write/queries",
        json={"writer": writer, "text": text, "tags": list(tags), "topic_id": topic_id},
    )


def judgment(query_id, doc_id, relevance, judge="anu", mode="first"):
    return {
        "judge": judge,
        "query_id": query_id,
        "doc_id": doc_id,
        "relevance": relevance,
        "mode": mode,
    }


def test_the_page_loads_as_html_with_no_corpus_text(writing):
    client, _ = writing
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert LEAK_MARK not in response.text


def test_the_page_fits_a_phone_and_loads_nothing_from_outside(writing):
    page = writing[0].get("/").text
    assert 'name="viewport"' in page
    assert "width=device-width" in page
    assert not re.search(r"""(src|href)=["']https?://""", page)


def test_the_query_box_does_not_nudge_people_to_clean_up(writing):
    page = writing[0].get("/").text
    box = re.search(r"<textarea[^>]*>", page)[0]
    assert 'spellcheck="false"' in box
    assert "placeholder" not in box


def test_the_judging_rule_is_on_the_page(writing):
    page = writing[0].get("/").text
    assert "Judge the answer, not the topic." in page
    assert "Does not answer" in page
    assert "Partly helps" in page
    assert "Answers" in page


def test_the_page_never_builds_html_from_data(writing):
    assert "innerHTML" not in writing[0].get("/").text


def test_interactive_docs_are_off(writing):
    client, _ = writing
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_state_reports_the_stage(writing):
    client, store = writing
    assert client.get("/api/state").json() == {"stage": "writing", "pool_ready": False}
    add(client)
    freeze_queries("v1.0", store.directory)
    assert client.get("/api/state").json()["stage"] == "queries_frozen"


def test_writing_saves_a_human_row_with_machine_tags(writing):
    client, store = writing
    response = add(client, "paisa kab", ["casual", "long"])
    assert response.status_code == 201
    row = store.queries()[0]
    assert row.provenance == "human"
    assert row.author == "chai"
    assert row.tags == ["casual", "short"]


def test_the_domain_comes_from_the_topic(writing):
    client, store = writing
    setup = client.get("/api/write/setup", params={"writer": "chai"}).json()
    from hinglish_search.annotate.topics import topic_by_id

    topic = next(item for item in setup["topics"] if topic_by_id(item["topic_id"]).domain)
    add(client, topic_id=topic["topic_id"])
    assert store.queries()[0].domain == topic_by_id(topic["topic_id"]).domain


def test_setup_gives_prompts_labels_and_where_to_resume(writing):
    client, _ = writing
    add(client)
    setup = client.get("/api/write/setup", params={"writer": "chai"}).json()
    assert setup["start"] == 1
    assert set(setup["topics"][0]) == {"topic_id", "prompt", "hints"}  # never the domain
    assert setup["topics"][0]["hints"]
    assert "roman_hindi" in setup["tags"]


def test_check_returns_machine_tags_and_refuses_problems(writing):
    client, _ = writing
    body = client.post("/api/write/check", json={"text": "paisa"}).json()
    assert body["auto_tags"] == ["short"]
    add(client, "mera paisa kab aayega")
    response = client.post("/api/write/check", json={"text": "mera paisa kab aayega"})
    assert response.status_code == 422
    assert "already in the set" in response.json()["detail"]


def test_a_refusal_carries_a_message_a_person_can_read(writing):
    response = add(writing[0], "mera number 9876543210 hai")
    assert response.status_code == 422
    assert "published" in response.json()["detail"]


def test_a_writer_without_a_grant_is_refused(writing):
    client, store = writing
    response = add(client, writer="stranger")
    assert response.status_code == 422
    assert "CC BY 4.0" in response.json()["detail"]
    assert store.queries() == []


def test_sign_in_refuses_an_unticked_grant_and_real_identities(writing):
    client, _ = writing
    missing = client.post("/api/people", json={"pseudonym": "bala", "grant": False})
    assert missing.status_code == 422
    email = client.post("/api/people", json={"pseudonym": "ram@example.com", "grant": True})
    assert email.status_code == 422


def test_sign_in_returns_the_folded_pseudonym(writing):
    response = writing[0].post("/api/people", json={"pseudonym": " CHAI ", "grant": False})
    assert response.json() == {"pseudonym": "chai"}


def test_progress_shows_counts_and_no_ones_text(writing):
    client, _ = writing
    add(client, "mera paisa kab aayega")
    response = client.get("/api/write/progress")
    assert response.json()["total"] == 1
    assert response.json()["writers"][0]["writer"] == "chai"
    assert "mera paisa" not in response.text


def test_a_writer_sees_only_their_own_queries(writing):
    client, _ = writing
    client.post("/api/people", json={"pseudonym": "bala", "grant": True})
    add(client, "mera paisa kab aayega")
    add(client, "paisa wapas kaise milega", writer="bala")
    mine = client.get("/api/write/mine", params={"writer": "bala"}).json()
    assert [row["text"] for row in mine] == ["paisa wapas kaise milega"]


def test_edit_and_delete_work_before_the_freeze(writing):
    client, store = writing
    query_id = add(client).json()["query_id"]
    edited = client.put(
        f"/api/write/queries/{query_id}",
        json={"writer": "chai", "text": "mera paisa kab milega", "tags": ["typo"]},
    )
    assert edited.status_code == 200
    assert store.queries()[0].text == "mera paisa kab milega"
    deleted = client.delete(f"/api/write/queries/{query_id}", params={"writer": "chai"})
    assert deleted.status_code == 204
    assert store.queries() == []


def test_editing_a_missing_query_is_not_found(writing):
    response = writing[0].put(
        "/api/write/queries/q9999", json={"writer": "chai", "text": "mera paisa", "tags": []}
    )
    assert response.status_code == 404


def test_write_mode_never_returns_document_text(writing):
    client, _ = writing
    query_id = add(client).json()["query_id"]
    responses = [
        client.get("/"),
        client.get("/api/state"),
        client.get("/api/write/setup", params={"writer": "chai"}),
        client.get("/api/write/progress"),
        client.get("/api/write/mine", params={"writer": "chai"}),
        client.post("/api/write/check", json={"text": "naya sawal"}),
        add(client, "ek aur sawal"),
        client.put(
            f"/api/write/queries/{query_id}",
            json={"writer": "chai", "text": "badla hua sawal", "tags": []},
        ),
        client.post("/api/write/import", json={"content": "query,writer\nnaya row,chai\n"}),
        client.delete(f"/api/write/queries/{query_id}", params={"writer": "chai"}),
    ]
    assert all(response.status_code < 300 for response in responses)
    assert not any(LEAK_MARK in response.text for response in responses)


def test_no_route_of_any_kind_shows_a_document_before_the_freeze(writing):
    client, _ = writing
    add(client)
    params = {"writer": "chai", "judge": "chai", "text": "Title", "mode": "first"}
    routes = [route for route in client.app.routes if isinstance(route, APIRoute)]
    gets = [route for route in routes if "GET" in route.methods]
    assert len(gets) >= 8  # the walk would prove nothing if routes were not found

    for route in gets:
        path = route.path.replace("{query_id}", "q0001")
        response = client.get(path, params=params)
        assert LEAK_MARK not in response.text, path
        if path.startswith("/api/judge"):
            assert response.status_code == 409, path


def test_judging_writes_are_refused_before_the_freeze(writing):
    client, _ = writing
    query_id = add(client).json()["query_id"]
    judge = {"judge": "chai", "query_id": query_id}
    assert (
        client.post("/api/judge/judgments", json=judgment(query_id, "d1", 2, "chai")).status_code
        == 409
    )
    assert client.post("/api/judge/no-answer", json=judge).status_code == 409
    assert client.post("/api/judge/restore", json=judge).status_code == 409


def test_new_rows_are_refused_after_the_freeze(writing):
    client, store = writing
    add(client)
    freeze_queries("v1.0", store.directory)
    response = add(client, "naya sawal")
    assert response.status_code == 409
    assert "frozen" in response.json()["detail"]
    assert len(store.queries()) == 1


def test_editing_frozen_queries_is_refused(writing):
    client, store = writing
    query_id = add(client).json()["query_id"]
    freeze_queries("v1.0", store.directory)
    before = store.path("queries.jsonl").read_bytes()

    edited = client.put(
        f"/api/write/queries/{query_id}",
        json={"writer": "chai", "text": "badla hua sawal", "tags": []},
    )
    deleted = client.delete(f"/api/write/queries/{query_id}", params={"writer": "chai"})
    checked = client.post("/api/write/check", json={"text": "badla hua sawal"})

    assert (edited.status_code, deleted.status_code, checked.status_code) == (409, 409, 409)
    assert store.path("queries.jsonl").read_bytes() == before


def test_import_works_before_the_freeze_and_is_refused_after(writing):
    client, store = writing
    body = {"content": "query,writer\nmera paisa,chai\n"}
    assert client.post("/api/write/import", json=body).json()["added"] == 1
    freeze_queries("v1.0", store.directory)
    assert client.post("/api/write/import", json=body).status_code == 409


def test_a_bad_csv_gets_a_readable_refusal(writing):
    response = writing[0].post("/api/write/import", json={"content": "a,b\n1,2\n"})
    assert response.status_code == 422
    assert "query and a writer" in response.json()["detail"]


def test_judging_before_pooling_is_refused(tmp_path):
    store = Store(tmp_path / "set")
    docs_path = tmp_path / "docs.jsonl"
    write_jsonl(docs_path, [make_doc("d1")])
    sign_in(store, "chai", grant=True)
    add_query(store, "chai", "mera paisa kab aayega")
    freeze_queries("v1.0", store.directory)
    client = TestClient(create_app(store.directory, docs_path))
    response = client.get("/api/judge/next", params={"judge": "chai"})
    assert response.status_code == 409
    assert "not pooled" in response.json()["detail"]


def test_a_judge_gets_a_query_with_title_and_text(judging):
    client, _ = judging
    state = client.get("/api/state").json()
    assert state == {"stage": "queries_frozen", "pool_ready": True}

    body = client.get("/api/judge/next", params={"judge": "anu"}).json()
    assert body["query"]["text"] == "mera paisa kab aayega"
    assert LEAK_MARK in body["query"]["docs"][0]["text"]
    assert body["query"]["docs"][0]["title"].startswith("Title of")
    assert body["counts"] == {"total": 2, "done": 0}


def test_a_judgment_is_saved_with_zeros_and_reports_the_query_state(judging):
    client, built = judging
    response = client.post("/api/judge/judgments", json=judgment("q0001", "d1", 0))
    assert response.json()["status"] == "open"
    response = client.post("/api/judge/judgments", json=judgment("q0001", "d2", 0))
    assert response.json()["status"] == "needs_answer"
    assert [row.relevance for row in built.store.qrels()] == [0, 0]


def test_only_grades_zero_one_and_two_are_accepted(judging):
    client, built = judging
    response = client.post("/api/judge/judgments", json=judgment("q0001", "d1", 3))
    assert response.status_code == 422
    assert built.store.qrels() == []


def test_judge_routes_have_no_way_to_change_query_text(judging):
    client, built = judging
    before = built.store.path("queries.jsonl").read_bytes()
    routes = [route for route in client.app.routes if isinstance(route, APIRoute)]
    writes = [
        route
        for route in routes
        if route.path.startswith("/api/judge")
        and route.methods & {"POST", "PUT", "PATCH", "DELETE"}
    ]
    assert {route.path for route in writes} == {
        "/api/judge/judgments",
        "/api/judge/no-answer",
        "/api/judge/restore",
    }
    body = judgment("q0001", "d1", 2) | {"text": "badla hua sawal"}
    client.post("/api/judge/judgments", json=body)
    assert built.store.path("queries.jsonl").read_bytes() == before


def test_the_no_answer_button_moves_the_query_and_undo_brings_it_back(judging):
    client, built = judging
    body = {"judge": "anu", "query_id": "q0002"}
    early = client.post("/api/judge/no-answer", json=body)
    assert early.status_code == 422
    assert "every document" in early.json()["detail"]

    client.post("/api/judge/judgments", json=judgment("q0002", "d2", 0))
    client.post("/api/judge/judgments", json=judgment("q0002", "d3", 0))
    assert client.post("/api/judge/no-answer", json=body).status_code == 204
    assert [query.query_id for query in built.store.no_answer()] == ["q0002"]

    assert client.post("/api/judge/restore", json=body).status_code == 204
    assert built.store.no_answer() == []


def test_search_finds_documents_outside_the_pool(tmp_path):
    docs = [make_doc("d1"), make_doc("missed", title="Lost luggage claims")]
    built = judging_set(tmp_path, {"mera paisa": ["d1"]}, docs=docs)
    client = TestClient(create_app(built.store.directory, built.docs_path))
    found = client.get("/api/judge/search", params={"text": "luggage"}).json()
    assert [doc["doc_id"] for doc in found] == ["missed"]

    saved = client.post("/api/judge/judgments", json=judgment("q0001", "missed", 2))
    assert saved.status_code == 200


def test_an_unknown_document_is_not_found(judging):
    response = judging[0].post("/api/judge/judgments", json=judgment("q0001", "ghost", 2))
    assert response.status_code == 404


def test_the_second_pass_stays_blind_over_the_api(judging):
    client, built = judging
    from hinglish_search.annotate.judging import second_sample

    query_id = second_sample(built.store.pool())[0]
    doc_id = built.store.pool()[query_id][0]
    client.post("/api/judge/judgments", json=judgment(query_id, doc_id, 2))

    body = client.get(
        f"/api/judge/queries/{query_id}", params={"judge": "bala", "mode": "second"}
    ).json()
    assert all(doc["grade"] is None for doc in body["query"]["docs"])
    saved = client.post(
        "/api/judge/judgments", json=judgment(query_id, doc_id, 0, judge="bala", mode="second")
    )
    assert saved.status_code == 200
    assert [row.judge for row in built.store.second_qrels()] == ["bala"]
    assert [row.judge for row in built.store.qrels()] == ["anu"]


def test_an_unknown_pass_is_refused(judging):
    response = judging[0].get("/api/judge/next", params={"judge": "anu", "mode": "third"})
    assert response.status_code == 422


def test_everything_stops_after_the_judgments_freeze(judging):
    client, built = judging
    for query_id, doc_id in (("q0001", "d1"), ("q0001", "d2"), ("q0002", "d2"), ("q0002", "d3")):
        client.post("/api/judge/judgments", json=judgment(query_id, doc_id, 2))
    freeze_judgments(built.store.directory, built.docs_path)

    assert client.get("/api/state").json()["stage"] == "judgments_frozen"
    assert client.get("/api/judge/next", params={"judge": "anu"}).status_code == 409
    assert client.post("/api/judge/judgments", json=judgment("q0001", "d1", 0)).status_code == 409
    assert add(client, "naya sawal", writer="anu").status_code == 409


def test_several_questions_stay_under_one_situation(writing):
    client, _ = writing
    topic_id = client.get("/api/write/setup", params={"writer": "chai"}).json()["topics"][0][
        "topic_id"
    ]
    assert add(client, text="mobile bill zyada aaya", topic_id=topic_id).status_code == 201
    assert (
        add(client, text="recharge kat gaya par plan nahi chala", topic_id=topic_id).status_code
        == 201
    )
    mine = client.get("/api/write/mine", params={"writer": "chai"}).json()
    assert [row["situation"] for row in mine] == [topic_id, topic_id]


def test_an_own_need_has_no_situation(writing):
    client, _ = writing
    add(client, text="mera apna sawaal")
    mine = client.get("/api/write/mine", params={"writer": "chai"}).json()
    assert mine[0]["situation"] is None


def test_editing_keeps_the_situation(writing):
    client, _ = writing
    topic_id = client.get("/api/write/setup", params={"writer": "chai"}).json()["topics"][0][
        "topic_id"
    ]
    query_id = add(client, text="mobile bill zyada aaya", topic_id=topic_id).json()["query_id"]
    edited = client.put(
        f"/api/write/queries/{query_id}",
        json={"writer": "chai", "text": "mobile ka bill bahut zyada aaya", "tags": []},
    )
    assert edited.status_code == 200
    assert edited.json()["situation"] == topic_id


def test_the_writing_page_is_served_at_write(writing):
    client, _ = writing
    response = client.get("/write")
    assert response.status_code == 200
    assert "Your questions" in response.text
