"""The export must reproduce torch, stay small and never leave a half-written folder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, numpy_helper
from sentence_transformers import SentenceTransformer

from hinglish_search.serve import export as export_module
from hinglish_search.serve.encoder import (
    MANIFEST_NAME,
    MODEL_NAME,
    TOKENIZER_NAME,
    OnnxEncoder,
    check_files,
)
from hinglish_search.serve.export import (
    DEFAULT_MAX_SEQ_LENGTH,
    ExportError,
    _text_settings,
    export_model,
    load_float_model,
)
from test_serve_tiny_models import (
    MAX_SEQ_LENGTH,
    VOCAB_SIZE,
    build_tiny_gemma,
    save_tiny_bert,
    save_tiny_qwen,
)

PROMPTS = {"query": "query ", "document": "passage "}
TEXTS = ["mera refund kab aayega", "pan card kho gaya ab kya karu mera refund kab aayega a short"]


@pytest.fixture(scope="module")
def bert_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save_tiny_bert(tmp_path_factory.mktemp("bert"), prompts=PROMPTS)


@pytest.fixture(scope="module")
def bert_export(bert_path: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    out_dir = tmp_path_factory.mktemp("bert-export")
    return out_dir, export_model(bert_path, out_dir)


def initializers(model_dir: Path) -> list[onnx.TensorProto]:
    return list(onnx.load(str(model_dir / MODEL_NAME)).graph.initializer)


def test_float_graph_matches_torch_exactly_on_every_route(
    bert_export: tuple[Path, dict], tmp_path: Path
) -> None:
    """export_model raises below 0.9999, so reaching this line already means parity."""
    _, bert = bert_export
    qwen = export_model(save_tiny_qwen(tmp_path / "qwen", prompts=PROMPTS), tmp_path / "out")
    assert bert["parity_with_torch"]["float_onnx_min_cosine"] >= 0.9999
    assert qwen["parity_with_torch"]["float_onnx_min_cosine"] >= 0.9999
    assert qwen["padding_side"] == "left"
    assert qwen["embedding_dim"] == 10  # the projection layer made it into the graph


def test_gemma_masks_survive_tracing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its sliding window is 4, so parity on longer text proves the mask stayed dynamic."""
    tiny = build_tiny_gemma(tmp_path)
    monkeypatch.setattr(export_module, "load_float_model", lambda _: tiny)
    manifest = export_model("tiny-gemma", tmp_path / "out")
    assert manifest["parity_with_torch"]["float_onnx_min_cosine"] >= 0.9999
    assert manifest["embedding_dim"] == 12


def test_gemma_sdpa_export_preserves_parity_when_supported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Older Torch exporters reject grouped query attention. Newer ones can trace it."""
    tiny = build_tiny_gemma(tmp_path)
    tiny[0].model.language_model.config._attn_implementation = "sdpa"
    monkeypatch.setattr(export_module, "load_float_model", lambda _: tiny)
    try:
        manifest = export_model("tiny-gemma", tmp_path / "out")
    except AssertionError as exc:
        if "enable_gqa" in str(exc):
            pytest.skip("This Torch exporter lacks grouped query attention support")
        raise
    assert manifest["parity_with_torch"]["float_onnx_min_cosine"] >= 0.9999


def test_loading_forces_eager_attention_and_float32(tmp_path: Path) -> None:
    saved = save_tiny_bert(tmp_path)
    half = SentenceTransformer(str(saved), device="cpu").to(torch.bfloat16)
    half.save(str(tmp_path / "half"))
    model = load_float_model(tmp_path / "half")
    assert model[0].model.config._attn_implementation == "eager"
    assert {parameter.dtype for parameter in model.parameters()} == {torch.float32}


def test_serving_path_tracks_torch_after_quantizing(
    bert_path: Path, bert_export: tuple[Path, dict]
) -> None:
    out_dir, _ = bert_export
    source = load_float_model(bert_path)
    served = OnnxEncoder(out_dir, threads=1).encode_queries(TEXTS)
    reference = source.encode(TEXTS, prompt=PROMPTS["query"], normalize_embeddings=True)
    assert np.sum(served * reference, axis=1).min() > 0.99


def test_token_table_is_quantized(bert_export: tuple[Path, dict]) -> None:
    """Skipping Gather is what produced the 681.8 MB file."""
    out_dir, _ = bert_export
    tables = [item for item in initializers(out_dir) if item.dims[:1] == [VOCAB_SIZE]]
    assert tables and all(item.data_type != TensorProto.FLOAT for item in tables)


def test_weights_use_the_reduced_range(bert_export: tuple[Path, dict]) -> None:
    """Seven bits, so AVX2 and non-VNNI x86 machines cannot saturate."""
    out_dir, _ = bert_export
    weights = [
        np.abs(numpy_helper.to_array(item).astype(np.int16)).max()
        for item in initializers(out_dir)
        if item.data_type == TensorProto.INT8 and item.dims
    ]
    assert weights and max(weights) <= 64


def test_graph_takes_text_only(bert_export: tuple[Path, dict]) -> None:
    out_dir, _ = bert_export
    graph = onnx.load(str(out_dir / MODEL_NAME), load_external_data=False).graph
    assert [item.name for item in graph.input] == ["input_ids", "attention_mask"]
    assert [item.name for item in graph.output] == ["sentence_embedding"]


def test_manifest_keeps_what_serving_needs(bert_export: tuple[Path, dict]) -> None:
    out_dir, manifest = bert_export
    assert json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8")) == manifest
    assert (manifest["query_prompt"], manifest["document_prompt"]) == ("query ", "passage ")
    assert manifest["max_seq_length"] == MAX_SEQ_LENGTH
    assert manifest["quantization"]["reduce_range"] is True
    assert "Gather" in manifest["quantization"]["op_types"]
    assert TOKENIZER_NAME in manifest["files"]
    assert (out_dir / TOKENIZER_NAME).exists()
    check_files(out_dir)


def test_model_size_leaves_out_the_tokenizer() -> None:
    """EmbeddingGemma 2's tokenizer is 32 MB, which would inflate the quoted 279 MB."""
    files = {
        MODEL_NAME: {"bytes": 3_000_000},
        f"{MODEL_NAME}.data": {"bytes": 271_000_000},
        TOKENIZER_NAME: {"bytes": 32_000_000},
    }
    assert export_module._model_megabytes(files) == 274.0


def test_a_local_path_does_not_leak_into_the_manifest(
    bert_path: Path, bert_export: tuple[Path, dict]
) -> None:
    _, manifest = bert_export
    assert manifest["source_model"] == bert_path.name
    assert str(bert_path.parent) not in json.dumps(manifest)


def test_a_hub_id_stays_whole() -> None:
    assert export_module._source_name("google/embeddinggemma-2") == "google/embeddinggemma-2"


def test_export_refuses_a_graph_that_ignores_padding(
    bert_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check must catch this, because tracing happily records a broken graph."""

    def forward_without_mask(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        features = {"input_ids": input_ids, "attention_mask": torch.ones_like(attention_mask)}
        for module in self.model:
            features = module(features)
        return features["sentence_embedding"]

    monkeypatch.setattr(export_module._EmbeddingGraph, "forward", forward_without_mask)
    with pytest.raises(ExportError, match="differs from torch"):
        export_model(bert_path, tmp_path)


def test_a_failed_export_leaves_the_folder_alone(
    bert_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export_model(bert_path, tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    monkeypatch.setattr(export_module, "FLOAT_MIN_COSINE", 1.1)
    with pytest.raises(ExportError):
        export_model(bert_path, tmp_path)

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_exporting_twice_does_not_grow_the_data_file(bert_path: Path, tmp_path: Path) -> None:
    """ONNX appends to an existing external data file, which would corrupt the model."""
    first = export_model(bert_path, tmp_path)
    second = export_model(bert_path, tmp_path)
    assert second["model_mb"] == first["model_mb"]
    check_files(tmp_path)


def test_an_export_replaces_a_stale_data_file(bert_path: Path, tmp_path: Path) -> None:
    (tmp_path / f"{MODEL_NAME}.data").write_bytes(b"left over from a bigger model")
    (tmp_path / f"{MODEL_NAME}.old").write_bytes(b"also stale")
    export_model(bert_path, tmp_path)
    assert not (tmp_path / f"{MODEL_NAME}.old").exists()
    check_files(tmp_path)


def test_no_scratch_folder_stays_behind(bert_export: tuple[Path, dict]) -> None:
    out_dir, _ = bert_export
    assert not list(out_dir.glob(".export-*"))


def test_a_model_with_no_limit_gets_the_serving_default(bert_path: Path) -> None:
    """EmbeddingGemma 2 reports a huge sentinel, and 8192 tokens is not a CPU serving limit."""
    model = load_float_model(bert_path)
    model.max_seq_length = 10**30
    assert _text_settings(model, None, None, None)["max_seq_length"] == DEFAULT_MAX_SEQ_LENGTH


def test_an_explicit_limit_wins_and_reaches_the_torch_side(bert_path: Path) -> None:
    model = load_float_model(bert_path)
    assert _text_settings(model, 8, None, None)["max_seq_length"] == 8
    assert model.max_seq_length == 8


def test_prompts_default_to_the_model_and_can_be_overridden(bert_path: Path) -> None:
    model = load_float_model(bert_path)
    default = _text_settings(model, None, None, None)
    assert default["query_prompt"] == "query "
    custom = _text_settings(model, None, "other ", "")
    assert (custom["query_prompt"], custom["document_prompt"]) == ("other ", "")


def test_a_model_without_prompts_gets_empty_ones(tmp_path: Path) -> None:
    model = load_float_model(save_tiny_bert(tmp_path))
    settings = _text_settings(model, None, None, None)
    assert (settings["query_prompt"], settings["document_prompt"]) == ("", "")
