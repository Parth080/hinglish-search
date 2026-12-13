import json
from pathlib import Path

import httpx
import pytest

from hinglish_search.gen.generate import (
    MAX_QUERY_TOKENS,
    HeldOutDocumentError,
    append_rows,
    ask_model,
    batch_to_rows,
    doc_seed,
    estimate_run,
    finished_doc_ids,
    generate_run,
    generator_name,
    load_train_docs,
    require_train,
    run_path,
)
from hinglish_search.gen.ollama import (
    ChatReply,
    ModelNotPulled,
    OllamaBadOutput,
    OllamaClient,
    OllamaError,
    OllamaUnavailable,
)
from hinglish_search.gen.prompts import PROMPT_VERSION, QueryBatch
from hinglish_search.schema import Doc, TrainQuery, read_jsonl

DOCS_FIXTURE = Path(__file__).parent / "fixtures" / "gen" / "docs.jsonl"
MODEL = "local-test:7b"
DIGEST = "sha256:0123456789abcdef0123"
GENERATOR = "local-test:7b@0123456789ab"
OPTIONS = {"temperature": 0.5}


def batch(**overrides) -> QueryBatch:
    fields = {
        "situation": "someone forgot a password",
        "roman_hindi": ["mera khata khul nahi raha", "naya password kaise banega"],
        "code_mixed": ["login nahi ho raha help chahiye", "password reset ka tarika kya hai"],
        "short": ["password bhool gaya"],
        "long": [
            "kal se koshish kar raha hu lekin site khul nahi rahi aur otp bhi nahi aa raha hai",
            "bhai ka phone number diya tha ab uska number band hai to main kya karu ab batao",
        ],
        "casual": ["yaar password yaad hi nahi aa raha"],
        "mixed_script": ["पासवर्ड bhool gaya kya karu"],
    }
    return QueryBatch(**(fields | overrides))


def reply(parsed: QueryBatch | None = None, seconds: float = 2.0) -> ChatReply:
    return ChatReply(parsed=parsed or batch(), seconds=seconds, prompt_tokens=100, output_tokens=50)


class FakeClient:
    """Records every request, and plays back scripted results by document title."""

    def __init__(self, script: dict[str, object] | None = None, digest: str = DIGEST) -> None:
        self.script = script or {}
        self.digest = digest
        self.requests: list[str] = []

    def model_digest(self, model: str) -> str:
        return self.digest

    def chat(self, model, messages, response_model, options=None):
        document = messages[1]["content"]
        self.requests.append(document)
        for title, outcome in self.script.items():
            if title in document:
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome
        return reply()


def corpus() -> list[Doc]:
    return read_jsonl(DOCS_FIXTURE, Doc)


def train_docs() -> list[Doc]:
    return [doc for doc in corpus() if doc.split == "train"]


def doc_with_split(split: str | None) -> Doc:
    return corpus()[0].model_copy(update={"split": split})


def row(doc_id: str, text: str = "koi query", generator: str = GENERATOR) -> TrainQuery:
    return TrainQuery(
        text=text,
        doc_id=doc_id,
        style="casual",
        generator=generator,
        prompt_version=PROMPT_VERSION,
    )


# The held-out wall. Everything here must hold before any request is sent.


@pytest.mark.parametrize("split", ["heldout", "heldout_source", None])
def test_require_train_rejects_everything_but_train(split):
    with pytest.raises(HeldOutDocumentError, match=rf"tax-1 \({split}\)"):
        require_train([doc_with_split(split)])


def test_require_train_accepts_train():
    require_train(train_docs())


@pytest.mark.parametrize("split", ["heldout", "heldout_source", None])
def test_a_run_given_a_held_out_document_raises_before_any_request(split, tmp_path):
    client = FakeClient()
    docs = train_docs() + [doc_with_split(split)]
    with pytest.raises(HeldOutDocumentError):
        generate_run(docs, client, MODEL, "r", OPTIONS, raw_dir=tmp_path)
    assert client.requests == []
    assert not run_path("r", tmp_path).exists()


@pytest.mark.parametrize("split", ["heldout", "heldout_source", None])
def test_the_estimate_raises_on_a_held_out_document_too(split):
    client = FakeClient()
    with pytest.raises(HeldOutDocumentError):
        estimate_run([doc_with_split(split)], client, MODEL, OPTIONS)
    assert client.requests == []


@pytest.mark.parametrize("split", ["heldout", "heldout_source", None])
def test_the_request_itself_refuses_a_held_out_document(split):
    # The last gate, for any future caller that skips the run-level check.
    client = FakeClient()
    with pytest.raises(HeldOutDocumentError):
        ask_model(doc_with_split(split), client, MODEL, OPTIONS)
    assert client.requests == []


def test_the_estimate_checks_every_document_not_only_its_sample():
    # The sample is small, so a held-out document could sit outside it unseen.
    docs = [
        train_docs()[0].model_copy(update={"doc_id": f"doc-{index}"}) for index in range(30)
    ] + [doc_with_split("heldout")]
    client = FakeClient()
    with pytest.raises(HeldOutDocumentError):
        estimate_run(docs, client, MODEL, OPTIONS, sample_size=2)
    assert client.requests == []


def test_loading_keeps_only_training_documents():
    docs = load_train_docs(DOCS_FIXTURE)
    assert [doc.doc_id for doc in docs] == ["tax-1", "tax-2", "bank-1"]
    assert {doc.split for doc in docs} == {"train"}


def test_loading_a_corpus_with_no_training_documents_raises(tmp_path):
    path = tmp_path / "docs.jsonl"
    path.write_text(DOCS_FIXTURE.read_text(encoding="utf-8").splitlines()[3] + "\n", "utf-8")
    with pytest.raises(ValueError, match="build the corpus"):
        load_train_docs(path)


# Rows.


def test_rows_record_the_model_and_prompt_version(tmp_path):
    generate_run(train_docs(), FakeClient(), MODEL, "r", OPTIONS, raw_dir=tmp_path)
    rows = read_jsonl(run_path("r", tmp_path), TrainQuery)
    assert rows
    assert {row.generator for row in rows} == {GENERATOR}
    assert {row.prompt_version for row in rows} == {PROMPT_VERSION}


def test_generator_name_pins_the_weights_behind_the_tag():
    assert generator_name("m:7b", "sha256:abcdef0123456789") == "m:7b@abcdef012345"
    assert generator_name("m:7b", "abcdef0123456789") == "m:7b@abcdef012345"


def test_each_style_keeps_its_name():
    rows = batch_to_rows(train_docs()[0], batch(), GENERATOR)
    counts = {style: sum(row.style == style for row in rows) for style in {r.style for r in rows}}
    assert counts == {
        "roman_hindi": 2,
        "code_mixed": 2,
        "short": 1,
        "long": 2,
        "casual": 1,
        "mixed_script": 1,
    }


def test_whitespace_is_tidied():
    rows = batch_to_rows(train_docs()[0], batch(short=["  password   bhool\ngaya "]), GENERATOR)
    assert "password bhool gaya" in [row.text for row in rows]


def test_devanagari_outside_the_mixed_slot_is_dropped():
    rows = batch_to_rows(
        train_docs()[0],
        batch(short=["पासवर्ड भूल गया"], casual=["yaar पासवर्ड bhool gaya"]),
        GENERATOR,
    )
    assert {row.style for row in rows} == {"roman_hindi", "code_mixed", "long", "mixed_script"}


@pytest.mark.parametrize("text", ["पासवर्ड भूल गया", "password bhool gaya"])
def test_a_mixed_slot_needs_both_scripts(text):
    rows = batch_to_rows(train_docs()[0], batch(mixed_script=[text]), GENERATOR)
    assert "mixed_script" not in {row.style for row in rows}


def test_text_with_no_words_or_too_many_is_dropped():
    too_long = " ".join(["shabd"] * (MAX_QUERY_TOKENS + 1))
    rows = batch_to_rows(train_docs()[0], batch(short=["?!"], casual=[too_long]), GENERATOR)
    assert not {"short", "casual"} & {row.style for row in rows}


def test_a_seed_is_stable_across_processes():
    # Python's own hash() differs per process, which would make reruns differ.
    assert doc_seed("tax-1") == 504285170
    assert doc_seed("tax-1") != doc_seed("tax-2")


def test_each_document_is_asked_with_its_own_seed():
    seeds: list[int] = []

    class Spy(FakeClient):
        def chat(self, model, messages, response_model, options=None):
            seeds.append(options["seed"])
            assert options["temperature"] == OPTIONS["temperature"]
            return reply()

    for doc in train_docs():
        ask_model(doc, Spy(), MODEL, OPTIONS)
    assert seeds == [doc_seed(doc.doc_id) for doc in train_docs()]


# Resume.


def test_a_restart_skips_finished_documents(tmp_path):
    docs = train_docs()
    first = FakeClient()
    generate_run(docs[:2], first, MODEL, "r", OPTIONS, raw_dir=tmp_path)
    assert len(first.requests) == 2

    second = FakeClient()
    report = generate_run(docs, second, MODEL, "r", OPTIONS, raw_dir=tmp_path)

    assert len(second.requests) == 1
    assert docs[2].title in second.requests[0]
    assert (report.skipped, report.generated) == (2, 1)


def test_a_finished_run_makes_no_requests_and_adds_no_rows(tmp_path):
    generate_run(train_docs(), FakeClient(), MODEL, "r", OPTIONS, raw_dir=tmp_path)
    before = run_path("r", tmp_path).read_bytes()

    client = FakeClient()
    report = generate_run(train_docs(), client, MODEL, "r", OPTIONS, raw_dir=tmp_path)

    assert client.requests == []
    assert report.rows == 0
    assert run_path("r", tmp_path).read_bytes() == before


def test_each_document_gets_exactly_one_append(tmp_path, monkeypatch):
    import hinglish_search.gen.generate as module

    appended: list[list[TrainQuery]] = []
    monkeypatch.setattr(module, "append_rows", lambda path, rows: appended.append(list(rows)))

    generate_run(train_docs(), FakeClient(), MODEL, "r", OPTIONS, raw_dir=tmp_path)

    assert [{row.doc_id for row in rows} for rows in appended] == [
        {"tax-1"},
        {"tax-2"},
        {"bank-1"},
    ]


def test_appending_adds_to_the_file(tmp_path):
    path = tmp_path / "raw" / "r.jsonl"
    append_rows(path, [row("a")])
    append_rows(path, [row("b"), row("b", "doosri query")])
    assert [item.doc_id for item in read_jsonl(path, TrainQuery)] == ["a", "b", "b"]


def test_each_append_is_forced_to_disk(tmp_path, monkeypatch):
    # The file is the only record of hours of work, so a crash must not lose it.
    synced: list[int] = []
    monkeypatch.setattr("hinglish_search.gen.generate.os.fsync", synced.append)
    append_rows(tmp_path / "r.jsonl", [row("a")])
    assert len(synced) == 1


def test_appended_devanagari_stays_readable(tmp_path):
    path = tmp_path / "r.jsonl"
    append_rows(path, [row("a", "पासवर्ड bhool gaya")])
    assert "पासवर्ड" in path.read_text(encoding="utf-8")


def test_a_torn_last_write_is_regenerated_without_duplicates(tmp_path):
    docs = train_docs()
    generate_run(docs, FakeClient(), MODEL, "r", OPTIONS, raw_dir=tmp_path)
    path = run_path("r", tmp_path)
    data = path.read_bytes()
    path.write_bytes(data[:-40])  # the crash cut the last row of the last document

    client = FakeClient()
    generate_run(docs, client, MODEL, "r", OPTIONS, raw_dir=tmp_path)

    assert len(client.requests) == 1
    assert docs[2].title in client.requests[0]
    rows = read_jsonl(path, TrainQuery)
    per_doc = {doc.doc_id: sum(row.doc_id == doc.doc_id for row in rows) for doc in docs}
    assert per_doc == {"tax-1": 9, "tax-2": 9, "bank-1": 9}


def test_finished_ids_of_a_missing_file_are_empty(tmp_path):
    assert finished_doc_ids(tmp_path / "absent.jsonl", GENERATOR) == set()


def test_a_run_refuses_to_mix_two_models(tmp_path):
    generate_run(train_docs()[:1], FakeClient(), MODEL, "r", OPTIONS, raw_dir=tmp_path)
    moved_tag = FakeClient(digest="sha256:ffffffffffffffffffff")
    with pytest.raises(ValueError, match="new run name"):
        generate_run(train_docs(), moved_tag, MODEL, "r", OPTIONS, raw_dir=tmp_path)
    assert moved_tag.requests == []


def test_a_run_refuses_to_mix_two_prompt_versions(tmp_path):
    path = run_path("r", tmp_path)
    old = row("tax-1").model_copy(update={"prompt_version": "v0"})
    append_rows(path, [old])
    with pytest.raises(ValueError, match="new run name"):
        generate_run(train_docs(), FakeClient(), MODEL, "r", OPTIONS, raw_dir=tmp_path)


# Failures.


def test_a_bad_reply_costs_one_document_and_is_retried_next_time(tmp_path):
    docs = train_docs()
    flaky = FakeClient({docs[1].title: OllamaBadOutput("no valid reply")})
    report = generate_run(docs, flaky, MODEL, "r", OPTIONS, raw_dir=tmp_path)

    assert (report.generated, report.failed) == (2, 1)
    assert report.failed_doc_ids == ("tax-2",)
    written = {row.doc_id for row in read_jsonl(run_path("r", tmp_path), TrainQuery)}
    assert written == {"tax-1", "bank-1"}

    healthy = FakeClient()
    generate_run(docs, healthy, MODEL, "r", OPTIONS, raw_dir=tmp_path)
    assert len(healthy.requests) == 1
    assert docs[1].title in healthy.requests[0]


def test_a_document_with_nothing_usable_counts_as_failed(tmp_path):
    docs = train_docs()[:1]
    hindi_only = batch(
        roman_hindi=["हिंदी", "हिंदी दो"], code_mixed=["तीन", "चार"], short=["पांच"],
        long=["छह", "सात"], casual=["आठ"], mixed_script=["नौ"],
    )  # fmt: skip
    client = FakeClient({docs[0].title: reply(hindi_only)})
    report = generate_run(docs, client, MODEL, "r", OPTIONS, raw_dir=tmp_path)
    assert (report.generated, report.failed) == (0, 1)
    assert not run_path("r", tmp_path).exists()


@pytest.mark.parametrize("error", [OllamaUnavailable("down"), ModelNotPulled("missing")])
def test_a_dead_server_stops_the_run_at_once(error, tmp_path):
    docs = train_docs()
    client = FakeClient({docs[0].title: error})
    with pytest.raises(type(error)):
        generate_run(docs, client, MODEL, "r", OPTIONS, raw_dir=tmp_path)
    assert len(client.requests) == 1


def test_a_long_streak_of_failures_stops_the_run(tmp_path):
    client = FakeClient({"": OllamaError("timed out")})
    with pytest.raises(OllamaError, match="2 documents failed in a row"):
        generate_run(
            train_docs(), client, MODEL, "r", OPTIONS, raw_dir=tmp_path,
            max_consecutive_failures=2,
        )  # fmt: skip
    assert len(client.requests) == 2


def test_a_success_resets_the_failure_streak(tmp_path):
    docs = train_docs()
    client = FakeClient({docs[0].title: OllamaError("x"), docs[2].title: OllamaError("y")})
    report = generate_run(
        docs, client, MODEL, "r", OPTIONS, raw_dir=tmp_path, max_consecutive_failures=2
    )
    assert report.failed == 2


def test_limit_caps_new_documents_only(tmp_path):
    docs = train_docs()
    generate_run(docs, FakeClient(), MODEL, "r", OPTIONS, raw_dir=tmp_path, limit=1)
    client = FakeClient()
    report = generate_run(docs, client, MODEL, "r", OPTIONS, raw_dir=tmp_path, limit=1)
    assert len(client.requests) == 1
    assert report.skipped == 1


def test_the_report_averages_generation_time(tmp_path):
    docs = train_docs()
    client = FakeClient(
        {docs[0].title: reply(seconds=2.0), docs[1].title: reply(seconds=4.0),
         docs[2].title: reply(seconds=6.0)}
    )  # fmt: skip
    report = generate_run(docs, client, MODEL, "r", OPTIONS, raw_dir=tmp_path)
    assert report.seconds_per_doc == pytest.approx(4.0)


def test_a_run_through_the_real_client_writes_rows(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": MODEL, "digest": DIGEST}]})
        content = batch().model_dump_json()
        return httpx.Response(200, json={"message": {"content": content}, "done_reason": "stop"})

    with OllamaClient(transport=httpx.MockTransport(handler)) as client:
        generate_run(train_docs()[:1], client, MODEL, "r", OPTIONS, raw_dir=tmp_path)
    assert len(read_jsonl(run_path("r", tmp_path), TrainQuery)) == 9


# Estimate.


def test_the_estimate_projects_all_training_documents_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    docs = train_docs() * 400  # 1,200 documents, sampled down to 3 distinct ids
    client = FakeClient()
    estimate = estimate_run(docs, client, MODEL, OPTIONS, sample_size=3)

    assert len(client.requests) == 3
    assert estimate.seconds_per_doc_mean == pytest.approx(2.0)
    assert estimate.documents_to_generate == 1200
    assert estimate.projected_hours == pytest.approx(1200 * 2.0 / 3600)
    assert estimate.usable_queries_per_doc == pytest.approx(9.0)
    assert estimate.output_tokens_per_second == pytest.approx(25.0)
    assert list(tmp_path.iterdir()) == []


def test_the_sample_is_spread_by_hash_not_by_file_order():
    # File order runs source by source, so the first few documents are not typical.
    docs = [
        train_docs()[0].model_copy(update={"doc_id": f"doc-{index}", "title": f"Title{index}?"})
        for index in range(50)
    ]
    client = FakeClient()
    estimate_run(docs, client, MODEL, OPTIONS, sample_size=5)
    asked = {doc.title for doc in docs if any(doc.title in text for text in client.requests)}
    assert len(asked) == 5
    assert asked != {doc.title for doc in docs[:5]}


def test_the_estimate_counts_failures_and_needs_one_success():
    docs = train_docs()
    client = FakeClient({docs[0].title: OllamaBadOutput("bad")})
    estimate = estimate_run(docs, client, MODEL, OPTIONS, sample_size=3)
    assert (estimate.sample_docs, estimate.failed) == (2, 1)

    hopeless = FakeClient({"": OllamaBadOutput("bad")})
    with pytest.raises(OllamaError, match="every document in the sample failed"):
        estimate_run(docs, hopeless, MODEL, OPTIONS, sample_size=3)


def test_the_estimate_reports_a_percentile_from_the_slow_end():
    docs = [
        train_docs()[0].model_copy(update={"doc_id": f"doc-{index}", "title": f"T{index}?"})
        for index in range(10)
    ]
    script = {doc.title: reply(seconds=float(i + 1)) for i, doc in enumerate(docs)}
    estimate = estimate_run(docs, FakeClient(script), MODEL, OPTIONS, sample_size=10)
    assert estimate.seconds_per_doc_mean == pytest.approx(5.5)
    assert estimate.seconds_per_doc_p90 == pytest.approx(10.0)


def test_generated_rows_are_plain_json_lines(tmp_path):
    generate_run(train_docs()[:1], FakeClient(), MODEL, "r", OPTIONS, raw_dir=tmp_path)
    first = json.loads(run_path("r", tmp_path).read_text(encoding="utf-8").splitlines()[0])
    assert set(first) == {"text", "doc_id", "style", "generator", "prompt_version"}
