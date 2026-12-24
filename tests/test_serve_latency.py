"""Latency numbers must name their machine and never claim to be typical."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from hinglish_search.schema import Query, write_jsonl
from hinglish_search.serve import latency as latency_module
from hinglish_search.serve.latency import (
    MACHINE_ONLY_NOTE,
    X86_UNMEASURED_NOTE,
    architecture_note,
    format_report,
    measure_latency,
    percentiles,
)
from test_serve_helpers import write_word_model

QUERIES = ["refund kab", "flight cancel", "pension"]


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    return write_word_model(tmp_path / "model")


@pytest.fixture
def report(model_dir: Path) -> dict:
    return measure_latency(model_dir, QUERIES, repeats=2)


def test_it_measures_one_and_four_threads(report: dict) -> None:
    assert sorted(report["by_threads"]) == ["1", "4"]
    assert report["by_threads"]["4"]["threads"] == 4


def test_each_thread_count_gets_its_own_session(
    model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    used: list[int] = []
    real_encoder = latency_module.OnnxEncoder

    def recording(folder: Path, threads: int) -> latency_module.OnnxEncoder:
        used.append(threads)
        return real_encoder(folder, threads=threads)

    monkeypatch.setattr(latency_module, "OnnxEncoder", recording)
    measure_latency(model_dir, QUERIES, repeats=1)
    assert used == [1, 4]


def test_each_timing_is_one_query_at_a_time(
    model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    batches: list[int] = []
    real_encode = latency_module.OnnxEncoder.encode_queries

    def recording(self: latency_module.OnnxEncoder, queries: list[str]):
        batches.append(len(queries))
        return real_encode(self, queries)

    monkeypatch.setattr(latency_module.OnnxEncoder, "encode_queries", recording)
    report = measure_latency(model_dir, QUERIES, thread_counts=(1,), repeats=2)
    assert report["by_threads"]["1"]["n"] == 6
    timed = batches[1:]  # the first call is the warm-up
    assert timed == [1] * 6


def test_warm_up_is_not_timed(model_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock_calls = {"count": 0}
    real_clock = latency_module.time.perf_counter

    def counting() -> float:
        clock_calls["count"] += 1
        return real_clock()

    monkeypatch.setattr(latency_module.time, "perf_counter", counting)
    measure_latency(model_dir, QUERIES, thread_counts=(1,), repeats=1)
    assert clock_calls["count"] == 2 * len(QUERIES)


def test_it_records_the_cpu_and_thread_count(report: dict) -> None:
    machine = report["machine"]
    assert machine["cpu_model"] and machine["cpu_model"] != "unknown"
    assert machine["architecture"]
    assert machine["logical_cpus"] >= 1


def test_it_records_what_was_timed_and_on_which_model(report: dict) -> None:
    assert report["n_queries"] == 3
    assert report["repeats"] == 2
    assert report["mean_tokens_per_query"] == pytest.approx(8 / 3, abs=0.1)
    assert "encode one query" in report["timed_span"]
    assert len(report["model"]["sha256"]) == 64


def test_percentiles_are_real_percentiles() -> None:
    values = list(range(1, 101))
    result = percentiles(values)
    assert result == {"p50_ms": 50.5, "p95_ms": 95.05, "n": 100}


def test_arm_results_say_x86_is_unmeasured() -> None:
    assert X86_UNMEASURED_NOTE in architecture_note("arm64")
    assert "x86 is unmeasured" in X86_UNMEASURED_NOTE


@pytest.mark.parametrize("name", ["x86_64", "AMD64"])
def test_x86_results_do_not_claim_x86_is_unmeasured(name: str) -> None:
    assert X86_UNMEASURED_NOTE not in architecture_note(name)
    assert MACHINE_ONLY_NOTE in architecture_note(name)


def test_the_printed_report_shows_the_note_and_every_number(report: dict) -> None:
    printed = format_report(report)
    assert report["machine"]["cpu_model"] in printed
    assert report["note"] in printed
    for result in report["by_threads"].values():
        assert f"p50 {result['p50_ms']} ms" in printed
        assert f"p95 {result['p95_ms']} ms" in printed


def test_nothing_calls_a_number_typical(report: dict) -> None:
    text = format_report(report) + json.dumps(report)
    assert "typical" not in text.lower()


def test_no_queries_is_an_error(model_dir: Path) -> None:
    with pytest.raises(ValueError, match="at least one query"):
        measure_latency(model_dir, [])


def test_the_command_reads_a_query_file_and_writes_a_report(
    model_dir: Path, tmp_path: Path
) -> None:
    queries_path = tmp_path / "queries.jsonl"
    rows = [
        Query(query_id=f"q{index}", text=text, provenance="llm-pilot")
        for index, text in enumerate(QUERIES)
    ]
    write_jsonl(queries_path, rows)
    out = tmp_path / "nested" / "latency.json"

    app = typer.Typer()
    app.command()(latency_module.main)
    result = CliRunner().invoke(app, [str(model_dir), str(queries_path), "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert "p50" in result.output
    assert json.loads(out.read_text(encoding="utf-8"))["n_queries"] == 3


def test_mac_cpu_name_falls_back_when_sysctl_is_blocked(monkeypatch):
    def denied(*args, **kwargs):
        raise latency_module.subprocess.CalledProcessError(1, args[0])

    monkeypatch.setattr(latency_module.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(latency_module.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(latency_module.subprocess, "run", denied)
    assert latency_module.cpu_model() == "arm64"
