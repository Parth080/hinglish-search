"""The quantization gate must fail on a real drop, including one hidden in Hindi."""

from __future__ import annotations

from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from hinglish_search.eval.retrievers import Retriever
from hinglish_search.schema import Qrel, Query, read_jsonl, write_jsonl
from hinglish_search.serve import verify as verify_module
from hinglish_search.serve.encoder import read_manifest
from hinglish_search.serve.export import export_model
from hinglish_search.serve.onnx_retriever import OnnxRetriever
from hinglish_search.serve.verify import (
    HEADLINE_METRICS,
    compare_results,
    side_specs,
    verify_quantization,
)
from test_serve_helpers import WORDS, make_doc, write_word_model
from test_serve_tiny_models import save_tiny_bert

FLOAT_SPEC = {
    "name": "word",
    "kind": "dense",
    "open_weight": True,
    "model": "some/model",
    "query_prompt": "querytag ",
    "document_prompt": "doctag ",
    "max_seq_length": 8192,
}


def metric_block(value: float) -> dict:
    return {name: {"mean": value} for name in HEADLINE_METRICS}


def per_query(*values: float) -> dict:
    return {
        f"q{index}": {name: value for name in HEADLINE_METRICS}
        for index, value in enumerate(values)
    }


def result(overall: float, hindi: float | None = None) -> dict:
    """A cut-down ``evaluate`` result. A ``None`` language has no queries."""
    language = {"en": {"n": 0}, "hi": {"n": 0}}
    if hindi is not None:
        language["hi"] = {"n": 2, "per_query": per_query(hindi, hindi), **metric_block(hindi)}
    return {
        "set": "pilot-dev",
        "overall": {"n": 2, **metric_block(overall)},
        "per_query": per_query(overall, overall),
        "language": language,
    }


def test_a_drop_within_tolerance_passes() -> None:
    report = compare_results(result(0.800), result(0.795), tolerance=0.01)
    assert report["passed"] and report["failures"] == []
    assert report["views"]["overall"]["mrr"]["drop"] == pytest.approx(0.005)


def test_a_drop_past_the_tolerance_fails_and_says_where() -> None:
    report = compare_results(result(0.80), result(0.75), tolerance=0.01)
    assert not report["passed"]
    assert len(report["failures"]) == len(HEADLINE_METRICS)
    assert any(line.startswith("overall: mrr dropped 0.0500") for line in report["failures"])


def test_a_drop_exactly_at_the_tolerance_passes() -> None:
    assert compare_results(result(0.75), result(0.5), tolerance=0.25)["passed"]


def test_float_rounding_cannot_fail_a_drop_of_exactly_the_tolerance() -> None:
    """One query in 100 moves a mean by 0.01, and 0.80 - 0.79 is slightly more than that."""
    assert 0.80 - 0.79 > 0.01
    assert compare_results(result(0.80), result(0.79), tolerance=0.01)["passed"]


def test_a_gain_never_fails() -> None:
    assert compare_results(result(0.70), result(0.90), tolerance=0.0)["passed"]


def test_damage_to_hindi_cannot_hide_behind_a_good_overall_score() -> None:
    """Answer groups credit either language copy, so overall alone would pass this."""
    report = compare_results(result(0.8, hindi=0.8), result(0.8, hindi=0.6), tolerance=0.01)
    assert not report["passed"]
    assert all(line.startswith("hi:") for line in report["failures"])


def test_a_language_with_no_queries_is_skipped() -> None:
    report = compare_results(result(0.8), result(0.8), tolerance=0.01)
    assert sorted(report["views"]) == ["overall"]


def test_rows_carry_a_paired_interval_so_noise_is_visible() -> None:
    float_result = result(0.5)
    int8_result = result(0.5)
    float_result["per_query"] = per_query(1.0, 0.0)
    int8_result["per_query"] = per_query(0.0, 1.0)
    row = compare_results(float_result, int8_result, 0.01)["views"]["overall"]["mrr"]
    assert row["gain_ci_low"] < 0 < row["gain_ci_high"]


def test_the_interval_describes_the_gain_of_int8_over_float() -> None:
    float_result, int8_result = result(0.0), result(1.0)
    row = compare_results(float_result, int8_result, 0.01)["views"]["overall"]["mrr"]
    assert row["gain_ci_low"] == row["gain_ci_high"] == 1.0


def test_both_sides_use_the_length_limit_of_the_export(tmp_path: Path) -> None:
    """A spec may allow 8192 tokens. Comparing that with 512 would blame quantization."""
    export_dir = write_word_model(tmp_path, max_seq_length=16)
    float_side, int8_side = side_specs(export_dir, FLOAT_SPEC)
    assert float_side["max_seq_length"] == int8_side["max_seq_length"] == 16
    assert FLOAT_SPEC["max_seq_length"] == 8192  # the shared spec is not changed


def test_only_the_kind_and_name_separate_the_sides(tmp_path: Path) -> None:
    float_side, int8_side = side_specs(write_word_model(tmp_path), FLOAT_SPEC)
    assert (float_side["kind"], int8_side["kind"]) == ("dense", "onnx")
    assert float_side["name"] != int8_side["name"]
    assert float_side["query_prompt"] == int8_side["query_prompt"]
    assert float_side["document_prompt"] == int8_side["document_prompt"]
    assert int8_side["model"] == str(tmp_path)


def test_both_sides_share_a_cache_folder_when_a_spec_names_one(tmp_path: Path) -> None:
    """Otherwise the int8 side would fall back to the default cache inside the project."""
    spec = FLOAT_SPEC | {"cache_dir": tmp_path / "cache"}
    float_side, int8_side = side_specs(write_word_model(tmp_path / "model"), spec)
    assert float_side["cache_dir"] == int8_side["cache_dir"] == tmp_path / "cache"


def test_neither_side_can_pass_as_a_baseline(tmp_path: Path) -> None:
    float_side, int8_side = side_specs(write_word_model(tmp_path), FLOAT_SPEC)
    assert float_side["baseline"] is False and int8_side["baseline"] is False


def test_a_spec_with_other_prompts_is_refused_by_the_int8_side(tmp_path: Path) -> None:
    export_dir = write_word_model(tmp_path / "model")
    spec = FLOAT_SPEC | {"query_prompt": "something else "}
    _, int8_side = side_specs(export_dir, spec)
    settings = {key: int8_side[key] for key in ("name", "model", "query_prompt")}
    with pytest.raises(ValueError, match="exported with"):
        OnnxRetriever(**settings, cache_dir=tmp_path / "cache")


def write_query_set(folder: Path) -> Path:
    folder.mkdir(parents=True)
    docs = [
        make_doc("en-refund", "refund kab", title="refund", group_id="g-refund"),
        make_doc("hi-refund", "refund kab", title="refund", group_id="g-refund", lang="hi"),
        make_doc("en-flight", "flight cancel", title="flight", group_id="g-flight"),
        make_doc("en-pension", "pension", title="pension", group_id="g-pension"),
    ]
    queries = [
        Query(query_id="q1", text="refund", provenance="llm-pilot", split="dev"),
        Query(query_id="q2", text="flight", provenance="llm-pilot", split="dev"),
        Query(query_id="q3", text="pension", provenance="llm-pilot", split="dev"),
        Query(query_id="q4", text="kab", provenance="llm-pilot", split="test"),
    ]
    qrels = [
        Qrel(query_id="q1", doc_id="en-refund"),
        Qrel(query_id="q2", doc_id="en-flight"),
        Qrel(query_id="q3", doc_id="en-pension"),
        Qrel(query_id="q4", doc_id="en-refund"),
    ]
    write_jsonl(folder / "docs.jsonl", docs)
    write_jsonl(folder / "queries.jsonl", queries)
    write_jsonl(folder / "qrels.jsonl", qrels)
    return folder


@pytest.fixture
def query_set_dir(tmp_path: Path) -> Path:
    return write_query_set(tmp_path / "set")


def use_word_models(
    monkeypatch: pytest.MonkeyPatch, float_dir: Path, int8_dir: Path, tmp_path: Path
) -> None:
    """Both sides run the word model, so a test controls exactly what each one knows."""

    def build(spec: dict) -> Retriever:
        folder = float_dir if spec["kind"] == "dense" else int8_dir
        retriever = OnnxRetriever(spec["name"], folder, threads=1, cache_dir=tmp_path / "cache")
        retriever.spec = spec
        return retriever

    monkeypatch.setattr(verify_module, "build_retriever", build)


def test_identical_sides_pass_end_to_end(
    tmp_path: Path, query_set_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = write_word_model(tmp_path / "model")
    use_word_models(monkeypatch, folder, folder, tmp_path)
    report = verify_quantization(folder, FLOAT_SPEC, query_set_dir)
    assert report["passed"]
    assert report["set"] == "set-dev"
    assert report["views"]["overall"]["n"] == 3  # the test query stayed out
    assert report["views"]["overall"]["mrr"]["drop"] == 0.0
    assert report["model"] == "word-model"
    assert len(report["model_sha256"]) == 64
    assert report["truncated_documents"] == 0


def test_a_damaged_model_fails_end_to_end(
    tmp_path: Path, query_set_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pension's vector moves onto flight's axis, as heavy quantization damage might."""
    good = write_word_model(tmp_path / "good")
    damaged_words = {**WORDS, "pension": [0.0, 1.0, 0.0, 0.0, 0.0]}
    damaged = write_word_model(tmp_path / "damaged", words=damaged_words)
    use_word_models(monkeypatch, good, damaged, tmp_path)
    report = verify_quantization(damaged, FLOAT_SPEC, query_set_dir)
    assert not report["passed"]
    assert any(line.startswith("overall: top1") for line in report["failures"])


def test_a_changed_export_is_refused_before_any_scoring(
    tmp_path: Path, query_set_dir: Path
) -> None:
    """A verdict only describes the bytes it measured."""
    folder = write_word_model(tmp_path / "model")
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        verify_quantization(folder, FLOAT_SPEC, query_set_dir)


def test_a_set_with_no_dev_queries_fails_instead_of_using_test(
    tmp_path: Path, query_set_dir: Path
) -> None:
    rows = read_jsonl(query_set_dir / "queries.jsonl", Query)
    write_jsonl(
        query_set_dir / "queries.jsonl", [row.model_copy(update={"split": "test"}) for row in rows]
    )
    with pytest.raises(ValueError, match="no dev queries"):
        verify_quantization(write_word_model(tmp_path / "model"), FLOAT_SPEC, query_set_dir)


def test_real_torch_and_real_int8_agree_end_to_end(tmp_path: Path, query_set_dir: Path) -> None:
    """No stand-ins: the float side is torch, the int8 side is the real export."""
    saved = save_tiny_bert(tmp_path / "bert", prompts={"query": "q ", "document": "d "})
    export_model(saved, tmp_path / "export")
    spec = {
        "name": "tiny",
        "kind": "dense",
        "open_weight": True,
        "model": str(saved),
        "query_prompt": "q ",
        "document_prompt": "d ",
        "cache_dir": tmp_path / "float-cache",
    }
    report = verify_quantization(tmp_path / "export", spec, query_set_dir, tolerance=1.0)
    assert report["passed"]
    assert read_manifest(tmp_path / "export")["max_seq_length"] == 32
    assert set(report["views"]) >= {"overall", "en"}
    assert len(list((tmp_path / "float-cache").iterdir())) == 2  # one file for each side


def test_the_command_exits_with_an_error_when_a_check_fails(
    tmp_path: Path, query_set_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = write_word_model(tmp_path / "good")
    damaged_words = {**WORDS, "pension": [0.0, 1.0, 0.0, 0.0, 0.0]}
    damaged = write_word_model(tmp_path / "damaged", words=damaged_words)
    use_word_models(monkeypatch, good, damaged, tmp_path)
    monkeypatch.setattr(verify_module, "get_spec", lambda _: FLOAT_SPEC)

    app = typer.Typer()
    app.command()(verify_module.main)
    result = CliRunner().invoke(app, [str(damaged), "word", str(query_set_dir)])
    assert result.exit_code == 1
    assert '"passed": false' in result.output
