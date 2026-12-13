import json
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel, Field

from hinglish_search.gen.ollama import (
    DEFAULT_URL,
    MAX_ATTEMPTS,
    ModelNotPulled,
    OllamaBadOutput,
    OllamaClient,
    OllamaError,
    OllamaUnavailable,
)

FIXTURE = Path(__file__).parent / "fixtures" / "gen" / "ollama_chat_reply.json"
MESSAGES = [{"role": "user", "content": "hello"}]


class Reply(BaseModel):
    answer: str
    items: list[str] = Field(min_length=2, max_length=2)


def good_reply() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def bad_reply(content: str = "not json", done_reason: str = "length") -> dict:
    return (
        good_reply()
        | {"message": {"role": "assistant", "content": content}}
        | {"done_reason": done_reason}
    )


def client_for(handler, sleeps: list[float] | None = None) -> OllamaClient:
    log = sleeps if sleeps is not None else []
    return OllamaClient(transport=httpx.MockTransport(handler), sleep=log.append)


def test_default_address_is_the_local_server():
    assert DEFAULT_URL == "http://localhost:11434"


def test_chat_sends_the_schema_and_validates_the_reply():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        assert request.url.path == "/api/chat"
        return httpx.Response(200, json=good_reply())

    with client_for(handler) as client:
        reply = client.chat("m", MESSAGES, Reply, {"temperature": 0.5})

    assert reply.parsed == Reply(answer="theek hai", items=["ek", "do"])
    body = seen[0]
    assert body["format"] == Reply.model_json_schema()
    assert body["format"]["properties"]["items"]["minItems"] == 2
    assert body["stream"] is False
    assert body["think"] is False
    assert body["options"] == {"temperature": 0.5}


def test_timing_leaves_out_model_loading():
    with client_for(lambda _: httpx.Response(200, json=good_reply())) as client:
        reply = client.chat("m", MESSAGES, Reply)
    assert reply.seconds == pytest.approx(3.0)
    assert reply.prompt_tokens == 400
    assert reply.output_tokens == 120


def test_server_down_gives_a_clear_error_after_retrying():
    attempts: list[int] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        raise httpx.ConnectError("connection refused", request=request)

    with (
        client_for(handler, sleeps) as client,
        pytest.raises(OllamaUnavailable, match="ollama serve"),
    ):
        client.chat("m", MESSAGES, Reply)

    assert len(attempts) == MAX_ATTEMPTS
    assert len(sleeps) == MAX_ATTEMPTS
    assert sleeps == sorted(sleeps), "backoff must grow"
    assert sleeps[0] < sleeps[-1]


def test_a_read_timeout_is_not_reported_as_server_down():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with client_for(handler) as client, pytest.raises(OllamaError, match="timed out") as caught:
        client.chat("m", MESSAGES, Reply)
    assert not isinstance(caught.value, OllamaUnavailable)


def test_missing_model_is_not_retried_and_says_what_to_do():
    attempts: list[int] = []

    def handler(_: httpx.Request) -> httpx.Response:
        attempts.append(1)
        return httpx.Response(404, json={"error": "model 'm' not found"})

    with client_for(handler) as client, pytest.raises(ModelNotPulled, match="ollama pull"):
        client.chat("m", MESSAGES, Reply)
    assert len(attempts) == 1


def test_a_server_error_is_retried():
    replies = [httpx.Response(500, json={"error": "busy"}), httpx.Response(200, json=good_reply())]

    with client_for(lambda _: replies.pop(0)) as client:
        assert client.chat("m", MESSAGES, Reply).parsed.answer == "theek hai"


def test_a_client_error_is_not_retried():
    attempts: list[int] = []

    def handler(_: httpx.Request) -> httpx.Response:
        attempts.append(1)
        return httpx.Response(400, json={"error": "bad schema"})

    with client_for(handler) as client, pytest.raises(OllamaError, match="bad schema"):
        client.chat("m", MESSAGES, Reply)
    assert len(attempts) == 1


def test_a_bad_reply_is_retried_with_a_new_seed():
    seeds: list[int] = []
    replies = [bad_reply(), good_reply()]

    def handler(request: httpx.Request) -> httpx.Response:
        seeds.append(json.loads(request.content)["options"]["seed"])
        return httpx.Response(200, json=replies.pop(0))

    with client_for(handler) as client:
        reply = client.chat("m", MESSAGES, Reply, {"seed": 7})

    assert reply.parsed.items == ["ek", "do"]
    assert seeds == [7, 8], "the same seed would give the same bad reply"


def test_a_reply_that_breaks_the_schema_counts_as_bad():
    wrong_shape = bad_reply(json.dumps({"answer": "x", "items": ["only one"]}), "stop")

    with (
        client_for(lambda _: httpx.Response(200, json=wrong_shape)) as client,
        pytest.raises(OllamaBadOutput, match="only one"),
    ):
        client.chat("m", MESSAGES, Reply)


def test_repeated_bad_replies_name_the_cause():
    with (
        client_for(lambda _: httpx.Response(200, json=bad_reply())) as client,
        pytest.raises(OllamaBadOutput, match="done_reason=length"),
    ):
        client.chat("m", MESSAGES, Reply)


def tags(*entries: dict) -> httpx.Response:
    return httpx.Response(200, json={"models": list(entries)})


def test_digest_finds_a_model_by_its_tag():
    listing = tags({"name": "other:7b", "digest": "aaa"}, {"name": "model:7b", "digest": "bbb"})
    with client_for(lambda _: listing) as client:
        assert client.model_digest("model:7b") == "bbb"


def test_digest_treats_a_bare_name_as_latest():
    with client_for(lambda _: tags({"name": "model:latest", "digest": "ccc"})) as client:
        assert client.model_digest("model") == "ccc"


def test_digest_of_a_model_not_pulled_says_what_to_do():
    with (
        client_for(lambda _: tags()) as client,
        pytest.raises(ModelNotPulled, match="ollama pull absent:latest"),
    ):
        client.model_digest("absent")


def test_a_cloud_model_is_refused():
    # Ollama serves cloud models under ordinary tags. Using one would send
    # document text off this machine, and the generator must stay local.
    listing = tags({"name": "model:7b", "digest": "ddd", "remote_host": "https://ollama.com:443"})
    with (
        client_for(lambda _: listing) as client,
        pytest.raises(OllamaError, match="must stay local"),
    ):
        client.model_digest("model:7b")
