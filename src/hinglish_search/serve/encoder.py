"""Turn text into embeddings on CPU, from a folder written by ``export.py``.

The retriever and the demo both encode through this class, so what the demo shows
is what the benchmark measured. It needs only numpy, onnxruntime and tokenizers,
which keeps torch off a small serving machine. The demo copies this file as it is,
so it must not import anything else from this package.

Queries and documents are encoded differently on purpose. Dynamic quantization
picks its scale from each batch, so an embedding shifts slightly with its batch
mates. A search box sees one query at a time, so queries are always measured that
way. Documents are built offline and go in batches for speed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MANIFEST_NAME = "manifest.json"
MODEL_NAME = "model.onnx"
TOKENIZER_NAME = "tokenizer.json"
OUTPUT_NAME = "sentence_embedding"
DEFAULT_THREADS = 4
DEFAULT_BATCH_SIZE = 16
NORM_FLOOR = 1e-12  # the same floor torch.nn.functional.normalize uses


def sha256_of(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_manifest(model_dir: str | Path) -> dict:
    return json.loads((Path(model_dir) / MANIFEST_NAME).read_text(encoding="utf-8"))


def check_files(model_dir: str | Path) -> None:
    """Raise unless every file matches the manifest's size and checksum.

    A score only describes the exact bytes it was measured on, so anything that
    reports or ships a model checks them first.
    """
    model_dir = Path(model_dir)
    for name, expected in read_manifest(model_dir)["files"].items():
        path = model_dir / name
        if not path.exists():
            raise ValueError(f"{path} is listed in the manifest but missing")
        if path.stat().st_size != expected["bytes"] or sha256_of(path) != expected["sha256"]:
            raise ValueError(f"{path} does not match its manifest entry")


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to unit length, so a dot product is cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, NORM_FLOOR, None)


def _load_tokenizer(model_dir: Path, manifest: dict) -> Tokenizer:
    tokenizer = Tokenizer.from_file(str(model_dir / TOKENIZER_NAME))
    tokenizer.enable_truncation(
        max_length=manifest["max_seq_length"], direction=manifest["truncation_side"]
    )
    tokenizer.enable_padding(
        direction=manifest["padding_side"],
        pad_id=manifest["pad_token_id"],
        pad_token=manifest["pad_token"],
    )
    return tokenizer


def _load_session(model_path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])


class OnnxEncoder:
    """Prompts, tokenizes, runs the model and normalizes, all on CPU."""

    def __init__(self, model_dir: str | Path, threads: int = DEFAULT_THREADS) -> None:
        model_dir = Path(model_dir)
        self.manifest = read_manifest(model_dir)
        self.query_prompt: str = self.manifest["query_prompt"]
        self.document_prompt: str = self.manifest["document_prompt"]
        self.dimension: int = self.manifest["embedding_dim"]
        self._tokenizer = _load_tokenizer(model_dir, self.manifest)
        self._session = _load_session(model_dir / MODEL_NAME, threads)

    def token_count(self, query: str) -> int:
        """Tokens one query becomes, prompt included. Latency depends on this."""
        return len(self._tokenizer.encode(self.query_prompt + query).ids)

    def count_truncated_documents(self, texts: Sequence[str]) -> int:
        """How many documents lose text to the length limit, so a low limit gets disclosed."""
        prompted = [self.document_prompt + text for text in texts]
        return sum(bool(item.overflowing) for item in self._tokenizer.encode_batch(prompted))

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        """Encode one padded batch of texts that already carry their prompt."""
        encodings = self._tokenizer.encode_batch(list(texts))
        feed = {
            "input_ids": np.array([item.ids for item in encodings], dtype=np.int64),
            "attention_mask": np.array([item.attention_mask for item in encodings], dtype=np.int64),
        }
        vectors = self._session.run([OUTPUT_NAME], feed)[0]
        if not np.isfinite(vectors).all():
            raise ValueError("the model produced a NaN or infinite embedding")
        return normalize_rows(vectors)

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        """Embed queries one at a time, as a search box would."""
        rows = [self._embed([self.query_prompt + query]) for query in queries]
        return np.vstack(rows) if rows else np.empty((0, self.dimension), dtype=np.float32)

    def encode_documents(
        self, texts: Sequence[str], batch_size: int = DEFAULT_BATCH_SIZE
    ) -> np.ndarray:
        """Embed documents in batches of similar length, to keep padding low."""
        result = np.empty((len(texts), self.dimension), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        for start in range(0, len(order), batch_size):
            chosen = order[start : start + batch_size]
            result[chosen] = self._embed([self.document_prompt + texts[i] for i in chosen])
        return result
