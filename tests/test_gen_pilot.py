"""Check the failures seen in the first pilot and preserve reproducible retries."""

import json
from types import SimpleNamespace

import pytest

from hinglish_search.gen import pilot


def batch(number=1):
    queries = [
        "tax refund",
        "mera paisa abhi tak nahi aaya",
        "refund status online kaise dekhu",
        "pichle mahine paise wapas milne the lekin abhi tak bank me nahi aaye",
        "mera रिफंड abhi tak nahi aaya",
    ]
    return pilot.Batch(
        samples=[
            pilot.Sample(
                situation=number,
                style=style,
                person=f"Distinct test need {index}",
                query=f"{query} case{number}",
            )
            for index, (style, query) in enumerate(zip(pilot.STYLES, queries, strict=True))
        ]
    )


def test_a_batch_with_every_requested_style_passes():
    assert pilot.check_batch(batch(), 1, set()) == []


def test_short_repeated_queries_cannot_pass_as_long_or_mixed_script():
    rows = batch()
    rows.samples[3].query = "refund status kaise dekhu"
    rows.samples[4].query = "refund status kaise dekhu"
    errors = " ".join(pilot.check_batch(rows, 1, set()))
    assert "10-14 words" in errors
    assert "Devanagari" in errors
    assert "duplicate query" in errors


def test_duplicates_against_previous_situations_are_rejected():
    rows = batch()
    seen = {pilot.query_key(rows.samples[0].query.upper() + "!")}
    assert "duplicate query" in " ".join(pilot.check_batch(rows, 1, seen))


def test_repeated_people_and_wrong_order_are_rejected():
    rows = batch()
    rows.samples[2].person = rows.samples[1].person
    rows.samples[0], rows.samples[1] = rows.samples[1], rows.samples[0]
    errors = " ".join(pilot.check_batch(rows, 1, set()))
    assert "repeated person" in errors
    assert "style=keywords" in errors


def test_mixed_script_is_one_standalone_word_and_no_scholarly_accents():
    rows = batch()
    rows.samples[4].query = "merafooरिफंड abhi tak nahi aaya"
    assert "standalone" in " ".join(pilot.check_batch(rows, 1, set()))
    rows.samples[4].query = "mera रिफंड abhi tāk nahi aaya"
    assert "without accents" in " ".join(pilot.check_batch(rows, 1, set()))


def test_the_source_prompt_supplies_exactly_ten_situations(tmp_path):
    path = tmp_path / "prompt.txt"
    path.write_text("Situations:\n" + "\n".join(f"{n}. Case {n}" for n in range(1, 11)))
    _, situations = pilot.load_situations(path)
    assert situations[10] == "Case 10"
    path.write_text("No situations supplied")
    with pytest.raises(ValueError, match="Situations:"):
        pilot.load_situations(path)


class Client:
    def __init__(self, fail_first=False):
        self.calls = []
        self.fail_first = fail_first

    def model_digest(self, model):
        return "test-local-weight-digest"

    def chat(self, model, messages, response_model, options):
        text = messages[0]["content"]
        self.calls.append(text)
        number = 1 if "Situation 1:" in text else 2
        rows = batch(number)
        if self.fail_first and len(self.calls) == 1:
            rows.samples[3].query = "too short"
        return SimpleNamespace(parsed=rows)


def test_rejected_attempts_are_logged_and_retry_feedback_is_sent(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(pilot, "ollama_command", lambda *args: commands.append(args))
    client = Client(fail_first=True)
    pilot.run_model(client, "qwen35", "original prompt", {1: "One situation"}, tmp_path, 3, False)
    history = json.loads((tmp_path / "qwen35/attempts.json").read_text())
    assert [row["accepted"] for row in history] == [False, True]
    assert "10-14 words" in client.calls[1]
    assert "Situation 2:" not in client.calls[0]
    assert commands == [("stop", "qwen3.5:9b")]
    summary = pilot.report(tmp_path, ["qwen35"])[0]
    assert summary["samples"] == 5
    assert summary["first_pass_batches"] == 0
    assert summary["attempts"] == 2
    assert "qwen35" not in (tmp_path / "review.csv").read_text(encoding="utf-8-sig")
    metadata = json.loads((tmp_path / "qwen35/metadata.json").read_text())
    assert metadata["provenance"] == "llm-pilot"
    assert metadata["digest"] == "test-local-weight-digest"


def test_resuming_reuses_valid_batches_and_refuses_a_changed_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "ollama_command", lambda *args: None)
    client = Client()
    situations = {1: "First", 2: "Second"}
    pilot.run_model(client, "qwen35", "original", situations, tmp_path, 3, False)
    saved = (tmp_path / "qwen35/samples.json").read_bytes()
    pilot.run_model(client, "qwen35", "original", situations, tmp_path, 3, False)
    assert len(client.calls) == 2
    assert len(json.loads(saved)) == 10
    with pytest.raises(ValueError, match="prompt changed"):
        pilot.run_model(client, "qwen35", "changed", situations, tmp_path, 3, False)
    assert (tmp_path / "qwen35/samples.json").read_bytes() == saved


def test_failed_batches_are_not_padded_with_invented_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "ollama_command", lambda *args: None)
    pilot.run_model(Client(fail_first=True), "qwen35", "original", {1: "First"}, tmp_path, 1, False)
    assert not (tmp_path / "qwen35/samples.json").exists()
    assert pilot.report(tmp_path, ["qwen35"])[0]["samples"] == 0


def test_download_failure_preserves_the_real_error_and_uses_local_server(monkeypatch):
    calls = []

    def failed(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="\x1b[31mError: manifest unavailable for this quantization\x1b[0m",
        )

    monkeypatch.setattr(pilot.subprocess, "run", failed)
    with pytest.raises(
        pilot.OllamaError, match="manifest unavailable for this quantization"
    ) as caught:
        pilot.ollama_command("pull", "a-local-model")
    assert "\x1b" not in str(caught.value)
    assert calls[0][1]["env"]["OLLAMA_HOST"] == pilot.LOCAL_URL
    assert calls[0][1]["capture_output"] is True


def test_empty_download_errors_are_reported_clearly(monkeypatch):
    monkeypatch.setattr(
        pilot.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout=None, stderr=None),
    )
    with pytest.raises(pilot.OllamaError, match="Ollama returned no error details"):
        pilot.ollama_command("pull", "a-local-model")
