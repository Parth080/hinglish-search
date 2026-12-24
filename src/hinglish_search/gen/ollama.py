"""A small client for a local Ollama server.

Training queries come from a local open-weight model, never a commercial API (see
docs/DECISIONS.md), so this is the generator's only route to a model.

Replies use structured output. The JSON schema sent to Ollama comes from a pydantic
model, and the reply is validated against the same model, so the two cannot drift.

Failures are sorted by what the caller can do about them:

* ``OllamaUnavailable``: the server is down. Every later document would fail too.
* ``ModelNotPulled``: the model is missing, and only ``ollama pull`` fixes that.
* ``OllamaBadOutput``: this reply was unusable. Other documents may still work.
* ``OllamaError``: anything else, such as a timeout or a server error.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, Self, TypeVar

import httpx
from pydantic import BaseModel

DEFAULT_URL = "http://localhost:11434"
DEFAULT_TIMEOUT_SECONDS = 300.0
CONNECT_TIMEOUT_SECONDS = 5.0
MAX_ATTEMPTS = 3
BACKOFF_SECONDS = 2.0
KEEP_ALIVE = "30m"  # a run is one long sequence of calls, so keep the model loaded
NANOSECONDS = 1e9

ResponseT = TypeVar("ResponseT", bound=BaseModel)


class OllamaError(RuntimeError):
    """A call to Ollama failed."""


class OllamaUnavailable(OllamaError):
    """Nothing answered at the server address."""


class ModelNotPulled(OllamaError):
    """The server is up but does not have this model."""


class OllamaBadOutput(OllamaError):
    """The model's replies did not match the schema, even after retrying."""


@dataclass(frozen=True)
class ChatReply(Generic[ResponseT]):
    parsed: ResponseT
    seconds: float  # generation time, without the time spent loading the model
    prompt_tokens: int
    output_tokens: int


def _qualified(model: str) -> str:
    return model if ":" in model else f"{model}:latest"


class OllamaClient:
    def __init__(
        self,
        base_url: str = DEFAULT_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_attempts: int = MAX_ATTEMPTS,
        transport: httpx.BaseTransport | None = None,
        sleep=time.sleep,
    ) -> None:
        self._base_url = base_url
        self._max_attempts = max_attempts
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=base_url,
            timeout=httpx.Timeout(timeout_seconds, connect=CONNECT_TIMEOUT_SECONDS),
            transport=transport,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self._http.close()

    def _unavailable(self, error: Exception) -> OllamaUnavailable:
        return OllamaUnavailable(
            f"cannot reach Ollama at {self._base_url} ({error}). "
            "Start it with 'ollama serve' or open the Ollama app, then run this again."
        )

    def _request(self, method: str, path: str, body: Mapping | None = None) -> dict:
        """Send one request, retrying the failures that can pass by themselves."""
        failure: OllamaError = OllamaError("no attempt made")
        for attempt in range(self._max_attempts):
            try:
                response = self._http.request(method, path, json=body)
            except (httpx.ConnectError, httpx.ConnectTimeout) as error:
                failure = self._unavailable(error)
            except httpx.TimeoutException as error:
                failure = OllamaError(f"{path} timed out: {error!r}")
            except httpx.TransportError as error:
                failure = OllamaError(f"{path} failed: {error!r}")
            else:
                if response.status_code == 200:
                    return response.json()
                if response.status_code == 404:
                    raise ModelNotPulled(f"{self._error_text(response)}. Run 'ollama pull' first.")
                failure = OllamaError(
                    f"{path}: HTTP {response.status_code}: {self._error_text(response)}"
                )
                if response.status_code < 500:
                    raise failure
            self._sleep(BACKOFF_SECONDS * 2**attempt)
        raise failure

    @staticmethod
    def _error_text(response: httpx.Response) -> str:
        try:
            return str(response.json().get("error", response.text))
        except ValueError:
            return response.text

    def model_digest(self, model: str) -> str:
        """The exact weights behind a tag. Fails fast if the model cannot be used.

        Tags can move to new weights, so the digest is what makes a run traceable.
        Ollama can also serve cloud models under ordinary tags. Those would send
        document text off this machine, so they are refused here, before any request.
        """
        wanted = _qualified(model)
        for entry in self._request("GET", "/api/tags").get("models", []):
            if entry.get("name") == wanted:
                if entry.get("remote_host") or entry.get("remote_model"):
                    raise OllamaError(
                        f"{wanted} runs on {entry.get('remote_host')}, not on this machine. "
                        "The generator must stay local, see docs/DECISIONS.md."
                    )
                return entry["digest"]
        raise ModelNotPulled(f"model {wanted} is not pulled. Run 'ollama pull {wanted}' first.")

    def chat(
        self,
        model: str,
        messages: Sequence[Mapping[str, str]],
        response_model: type[ResponseT],
        options: Mapping[str, float | int] | None = None,
    ) -> ChatReply[ResponseT]:
        """Ask for a reply matching ``response_model``, and validate it.

        A bad reply is retried with a new seed when a seed is set, because the same
        seed would reproduce the same bad reply.
        """
        options = dict(options or {})
        problem = "no attempt made"
        for attempt in range(self._max_attempts):
            if "seed" in options and attempt:
                options["seed"] = int(options["seed"]) + 1
            payload = self._request(
                "POST",
                "/api/chat",
                {
                    "model": model,
                    "messages": list(messages),
                    "format": response_model.model_json_schema(),
                    "options": options,
                    "stream": False,
                    "think": False,
                    "keep_alive": KEEP_ALIVE,
                },
            )
            content = payload.get("message", {}).get("content", "")
            try:
                parsed = response_model.model_validate_json(content)
            except ValueError as error:
                reason = payload.get("done_reason", "unknown")
                problem = f"done_reason={reason}: {error}; reply began {content[:200]!r}"
                continue
            seconds = payload.get("total_duration", 0) - payload.get("load_duration", 0)
            return ChatReply(
                parsed=parsed,
                seconds=seconds / NANOSECONDS,
                prompt_tokens=payload.get("prompt_eval_count", 0),
                output_tokens=payload.get("eval_count", 0),
            )
        raise OllamaBadOutput(f"{model}: no valid reply in {self._max_attempts} tries: {problem}")
