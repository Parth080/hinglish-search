"""Export a saved sentence-transformers model to int8 ONNX for CPU serving.

Run ``python -m hinglish_search.serve.export MODEL OUT_DIR``. The folder it writes
holds the int8 model, the tokenizer and a manifest with the prompts, sizes and
checksums, so serving cannot drift from what the model expects.

Three things are easy to get wrong here, and each one has already cost a pilot:

* Attention must be eager. The TorchScript exporter cannot convert SDPA when a
  model has fewer key-value heads than attention heads, as Gemma does. The newer
  exporter needs onnxscript, which this project does not install, and
  optimum-onnx cannot be installed next to these library versions.
* Gather must be quantized along with MatMul and Gemm. The token table sits behind
  Gather and holds nearly half the weights. Leaving it out gave 681.8 MB, not 279.
* Tracing freezes whatever the example batch happens to do. So the example contains
  padding, and the finished graph is compared with torch at other lengths, at the
  truncation limit and inside a padded batch before anything is kept.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import typer
from onnxruntime.quantization import QuantType, quantize_dynamic
from sentence_transformers import SentenceTransformer

from hinglish_search.seqlen import set_max_length
from hinglish_search.serve.encoder import (
    MANIFEST_NAME,
    MODEL_NAME,
    OUTPUT_NAME,
    TOKENIZER_NAME,
    OnnxEncoder,
    sha256_of,
)

OPSET = 18
QUANTIZED_OPS = ("MatMul", "Gemm", "Gather")
DEFAULT_MAX_SEQ_LENGTH = 512  # EmbeddingGemma 2 ships no limit, so serving must set one
UNSET_LIMIT = 10**20  # a tokenizer with no limit reports a huge sentinel, not None
FLOAT_MIN_COSINE = 0.9999  # float ONNX must equal torch; rounding is all that may differ

_TRACE_TEXTS = ("short text", "a longer text, so that the short one needs padding in this batch")
_PARITY_QUERIES = ("mera refund kab aayega", "pan card kho gaya ab kya karu", "मेरा रिफंड कब आएगा?")
_PARITY_DOCUMENTS = (
    "A short document.",
    "Refunds are paid within a few working days of the return. " * 8,
    "This document is long enough to reach the truncation limit. " * 2000,
)


class ExportError(RuntimeError):
    """The exported graph does not reproduce the torch model."""


class _EmbeddingGraph(torch.nn.Module):
    """The whole pipeline as two tensors in and one out, which is what tracing needs.

    It calls the model's own modules, so pooling, any projection layer and the
    final normalization all export exactly as the model defines them.
    """

    def __init__(self, model: SentenceTransformer) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        features = {"input_ids": input_ids, "attention_mask": attention_mask}
        for module in self.model:
            features = module(features)
        return features[OUTPUT_NAME]


def load_float_model(model: str | Path) -> SentenceTransformer:
    """Load in float32, because float16 gives NaN or degraded EmbeddingGemma 2 output."""
    return SentenceTransformer(
        str(model),
        device="cpu",
        model_kwargs={"dtype": torch.float32, "attn_implementation": "eager"},
    )


def _text_settings(
    model: SentenceTransformer,
    max_seq_length: int | None,
    query_prompt: str | None,
    document_prompt: str | None,
) -> dict:
    """Everything serving must repeat to match torch, read from the model itself."""
    if max_seq_length is None:
        own_limit = model.max_seq_length
        unset = own_limit is None or own_limit >= UNSET_LIMIT
        max_seq_length = DEFAULT_MAX_SEQ_LENGTH if unset else own_limit
    set_max_length(model, max_seq_length)
    tokenizer = model.tokenizer
    return {
        "query_prompt": model.prompts.get("query", "") if query_prompt is None else query_prompt,
        "document_prompt": (
            model.prompts.get("document", "") if document_prompt is None else document_prompt
        ),
        "max_seq_length": max_seq_length,
        "padding_side": tokenizer.padding_side,
        "truncation_side": tokenizer.truncation_side,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "embedding_dim": model.get_embedding_dimension(),
    }


def _export_float(model: SentenceTransformer, path: Path, max_seq_length: int) -> None:
    example = model.tokenizer(
        list(_TRACE_TEXTS),
        padding=True,
        truncation=True,
        max_length=max_seq_length,
        return_tensors="pt",
    )
    with torch.no_grad():
        torch.onnx.export(
            _EmbeddingGraph(model).eval(),
            (example["input_ids"], example["attention_mask"]),
            str(path),
            input_names=["input_ids", "attention_mask"],
            output_names=[OUTPUT_NAME],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "length"},
                "attention_mask": {0: "batch", 1: "length"},
                OUTPUT_NAME: {0: "batch"},
            },
            opset_version=OPSET,
            dynamo=False,
        )


def quantize_int8(float_path: Path, int8_path: Path) -> None:
    """Quantize weights to int8.

    ``reduce_range`` gives up one bit so that AVX2 and non-VNNI x86 machines cannot
    saturate. Measured on ARM it costs almost nothing, and x86 is what most
    people will run this on.
    """
    quantize_dynamic(
        float_path,
        int8_path,
        op_types_to_quantize=list(QUANTIZED_OPS),
        per_channel=False,
        reduce_range=True,
        weight_type=QuantType.QInt8,
        use_external_data_format=True,
    )


def _prepare_folder(folder: Path, model: SentenceTransformer, settings: dict) -> None:
    """Give a model folder what ``OnnxEncoder`` reads, before the model is written."""
    folder.mkdir()
    model.tokenizer.backend_tokenizer.save(str(folder / TOKENIZER_NAME))
    (folder / MANIFEST_NAME).write_text(json.dumps(settings), encoding="utf-8")


def _min_cosine(model: SentenceTransformer, encoder: OnnxEncoder) -> float:
    """Lowest agreement with torch, on the path each text takes in serving."""
    pairs = [
        (encoder.encode_queries(_PARITY_QUERIES), _PARITY_QUERIES, encoder.query_prompt),
        (encoder.encode_documents(_PARITY_DOCUMENTS), _PARITY_DOCUMENTS, encoder.document_prompt),
    ]
    lowest = 1.0
    for vectors, texts, prompt in pairs:
        reference = model.encode(
            list(texts),
            prompt=prompt,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        lowest = min(lowest, float(np.sum(vectors * reference, axis=1).min()))
    return lowest


def _source_name(model: str | Path) -> str:
    """A hub id stays as it is. A local path keeps only its folder, as manifests ship."""
    return Path(model).name if Path(model).exists() else str(model)


def _file_entries(folder: Path) -> dict[str, dict]:
    names = sorted(path.name for path in folder.iterdir() if path.name != MANIFEST_NAME)
    return {
        name: {"bytes": (folder / name).stat().st_size, "sha256": sha256_of(folder / name)}
        for name in names
    }


def _model_megabytes(files: Mapping[str, dict]) -> float:
    """The model alone, because the size people quote does not include the tokenizer."""
    model_bytes = sum(entry["bytes"] for name, entry in files.items() if name != TOKENIZER_NAME)
    return round(model_bytes / 1e6, 1)


def _write_manifest(
    folder: Path, model: str | Path, settings: dict, float_cosine: float, int8_cosine: float
) -> dict:
    files = _file_entries(folder)
    manifest = {
        "source_model": _source_name(model),
        **settings,
        "opset": OPSET,
        "quantization": {
            "mode": "dynamic",
            "weight_type": "QInt8",
            "reduce_range": True,
            "per_channel": False,
            "op_types": list(QUANTIZED_OPS),
        },
        "model_mb": _model_megabytes(files),
        "files": files,
        "parity_with_torch": {
            "float_onnx_min_cosine": round(float_cosine, 6),
            "int8_min_cosine": round(int8_cosine, 6),
        },
        "versions": {
            package: version(package)
            for package in ("torch", "transformers", "sentence-transformers", "onnxruntime")
        },
    }
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (folder / MANIFEST_NAME).write_text(text, encoding="utf-8")
    return manifest


def export_model(
    model: str | Path,
    out_dir: str | Path,
    max_seq_length: int | None = None,
    query_prompt: str | None = None,
    document_prompt: str | None = None,
) -> dict:
    """Write the int8 model, tokenizer and manifest to ``out_dir``. Returns the manifest.

    Prompts and the length limit default to the model's own. Work happens in a
    temporary folder, so a failed check leaves ``out_dir`` as it was, and a repeat
    run cannot append to an old external data file.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = load_float_model(model)
    settings = _text_settings(source, max_seq_length, query_prompt, document_prompt)

    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".export-") as scratch:
        float_dir, int8_dir = Path(scratch) / "float", Path(scratch) / "int8"
        _prepare_folder(float_dir, source, settings)
        _prepare_folder(int8_dir, source, settings)

        _export_float(source, float_dir / MODEL_NAME, settings["max_seq_length"])
        float_cosine = _min_cosine(source, OnnxEncoder(float_dir))
        if float_cosine < FLOAT_MIN_COSINE:
            raise ExportError(
                f"float ONNX differs from torch: lowest cosine {float_cosine:.6f}, "
                f"need {FLOAT_MIN_COSINE}"
            )

        quantize_int8(float_dir / MODEL_NAME, int8_dir / MODEL_NAME)
        int8_cosine = _min_cosine(source, OnnxEncoder(int8_dir))
        manifest = _write_manifest(int8_dir, model, settings, float_cosine, int8_cosine)
        for stale in out_dir.glob(f"{MODEL_NAME}*"):
            stale.unlink()
        for item in int8_dir.iterdir():
            os.replace(item, out_dir / item.name)
    return manifest


def main(
    model: Annotated[str, typer.Argument(help="Saved model folder or hub id.")],
    out_dir: Annotated[Path, typer.Argument(help="Folder for the int8 model.")],
    max_seq_length: int | None = None,
    query_prompt: str | None = None,
    document_prompt: str | None = None,
) -> None:
    manifest = export_model(model, out_dir, max_seq_length, query_prompt, document_prompt)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    typer.run(main)
