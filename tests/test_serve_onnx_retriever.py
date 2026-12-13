"""The ONNX retriever must behave like every other retriever, and match torch."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hinglish_search.eval.retrievers import Unavailable, build_retriever
from hinglish_search.schema import doc_to_text
from hinglish_search.serve import export as export_module
from hinglish_search.serve.encoder import MODEL_NAME
from hinglish_search.serve.onnx_retriever import OnnxRetriever
from test_serve_helpers import make_doc, write_word_model
from test_serve_tiny_models import save_tiny_bert

DOCS = [
    make_doc("refund", "refund kab", title="refund"),
    make_doc("flight", "flight cancel", title="flight"),
    make_doc("pension", "pension", title="pension"),
]


def retriever(folder: Path, tmp_path: Path, **settings: object) -> OnnxRetriever:
    return OnnxRetriever("word", folder, cache_dir=tmp_path / "cache", threads=1, **settings)


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    return write_word_model(tmp_path / "model")


def test_search_returns_doc_ids_best_first(model_dir: Path, tmp_path: Path) -> None:
    searcher = retriever(model_dir, tmp_path)
    searcher.index(DOCS)
    assert searcher.search(["flight cancel"], k=2)[0][0] == "flight"
    assert searcher.search(["pension", "refund"], k=1) == [["pension"], ["refund"]]


def test_k_limits_the_results(model_dir: Path, tmp_path: Path) -> None:
    searcher = retriever(model_dir, tmp_path)
    searcher.index(DOCS)
    assert [len(row) for row in searcher.search(["refund"], k=2)] == [2]


def test_top_scores_are_cosines_for_thresholding(model_dir: Path, tmp_path: Path) -> None:
    searcher = retriever(model_dir, tmp_path)
    searcher.index(DOCS)
    match, nothing = searcher.top_scores(["refund", "zzz"])
    assert match > nothing
    assert -1.0 <= nothing <= match <= 1.0


def test_ties_break_on_doc_id_whatever_the_input_order(model_dir: Path, tmp_path: Path) -> None:
    twins = [make_doc("b", "refund", title="refund"), make_doc("a", "refund", title="refund")]
    searcher = retriever(model_dir, tmp_path)
    searcher.index(twins)
    assert searcher.search(["refund"], k=2) == [["a", "b"]]


def test_documents_go_through_doc_to_text(
    model_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every system must index identical text, title included."""
    searcher = retriever(model_dir, tmp_path)
    seen: list[str] = []
    real = searcher._encoder.encode_documents

    def recording(texts: list[str]) -> np.ndarray:
        seen.extend(texts)
        return real(texts)

    monkeypatch.setattr(searcher._encoder, "encode_documents", recording)
    searcher.index(DOCS[:1])
    assert seen == [doc_to_text(DOCS[0])]


def test_prompts_come_from_the_export(model_dir: Path, tmp_path: Path) -> None:
    searcher = retriever(model_dir, tmp_path)
    assert searcher.query_prompt == "querytag "
    assert searcher.document_prompt == "doctag "


@pytest.mark.parametrize(
    "setting",
    [{"query_prompt": "other "}, {"document_prompt": ""}, {"max_seq_length": 8192}],
)
def test_a_spec_that_disagrees_with_the_export_fails(
    setting: dict, model_dir: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="exported with"):
        retriever(model_dir, tmp_path, **setting)


def test_a_spec_may_repeat_the_export_settings(model_dir: Path, tmp_path: Path) -> None:
    searcher = retriever(
        model_dir,
        tmp_path,
        query_prompt="querytag ",
        document_prompt="doctag ",
        max_seq_length=16,
    )
    assert searcher.name == "word"


def test_build_retriever_reaches_it_through_the_onnx_kind(model_dir: Path, tmp_path: Path) -> None:
    spec = {
        "name": "word-int8",
        "kind": "onnx",
        "open_weight": True,
        "model": str(model_dir),
        "threads": 1,
        "cache_dir": tmp_path / "cache",
    }
    built = build_retriever(spec)
    assert isinstance(built, OnnxRetriever)
    assert built.spec == spec


def test_a_missing_export_is_unavailable_not_a_crash(tmp_path: Path) -> None:
    """A run over every spec skips what is not built, instead of stopping the open models."""
    with pytest.raises(Unavailable, match="no export"):
        retriever(tmp_path / "never-built", tmp_path)


def test_document_vectors_are_cached_and_reused(model_dir: Path, tmp_path: Path) -> None:
    first = retriever(model_dir, tmp_path)
    first.index(DOCS)
    assert len(list((tmp_path / "cache").iterdir())) == 1

    second = retriever(model_dir, tmp_path)
    second._encoder.encode_documents = None  # any call would now raise
    second.index(DOCS)
    assert second.search(["pension"], k=1) == [["pension"]]


def test_a_different_export_does_not_reuse_the_cache(model_dir: Path, tmp_path: Path) -> None:
    first = retriever(model_dir, tmp_path)
    first.index(DOCS)
    other = write_word_model(tmp_path / "other", max_seq_length=8)
    second = retriever(other, tmp_path)
    second.index(DOCS)
    assert len(list((tmp_path / "cache").iterdir())) == 2


def test_changed_weights_change_the_cache_key(model_dir: Path, tmp_path: Path) -> None:
    before = retriever(model_dir, tmp_path).cache_identity()
    second = retriever(model_dir, tmp_path)
    second._encoder.manifest["files"][MODEL_NAME]["sha256"] = "0" * 64
    assert second.cache_identity() != before


def test_int8_identity_never_collides_with_the_float_model(tmp_path: Path) -> None:
    int8 = retriever(write_word_model(tmp_path / "model"), tmp_path).cache_identity()
    assert int8["model"].endswith("-int8")


def test_truncated_documents_are_counted(tmp_path: Path) -> None:
    folder = write_word_model(tmp_path / "model", max_seq_length=4)
    searcher = retriever(folder, tmp_path)
    searcher.index(
        [
            make_doc("fits", "refund", title="kab"),
            make_doc("cut-by-its-prompt", "refund kab refund", title="kab"),
            make_doc("too-long", "refund kab refund kab refund kab", title="refund"),
        ]
    )
    assert searcher.truncated_documents == 2


def test_it_matches_the_torch_float_retriever_on_real_model_code(tmp_path: Path) -> None:
    """Same prompts, same truncation, same normalization, on a tiny real model."""
    saved = save_tiny_bert(tmp_path / "bert", prompts={"query": "query ", "document": "passage "})
    export_module.export_model(saved, tmp_path / "out")
    docs = [
        make_doc("one", "refunds are paid within few working days", title="refund"),
        make_doc("two", "pan card kho gaya", title="card"),
    ]
    float_spec = {
        "name": "bert-float",
        "kind": "dense",
        "open_weight": True,
        "model": str(saved),
        "query_prompt": "query ",
        "document_prompt": "passage ",
        "cache_dir": tmp_path / "float-cache",
    }
    torch_side = build_retriever(float_spec)
    onnx_side = retriever(tmp_path / "out", tmp_path)
    torch_side.index(docs)
    onnx_side.index(docs)
    assert onnx_side.search(["mera refund kab aayega"], 2) == torch_side.search(
        ["mera refund kab aayega"], 2
    )
    assert onnx_side.top_scores(["pan card"])[0] == pytest.approx(
        torch_side.top_scores(["pan card"])[0], abs=0.01
    )
