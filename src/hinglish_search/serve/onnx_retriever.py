"""Search with an exported model on CPU, as spec kind ``onnx``.

It subclasses the benchmark's embedding retriever, so caching, tie-breaking and the
NaN checks are the same code the torch models run. Only the encoder differs.

A spec may repeat the prompts and length limit, but it cannot change them. A model
is exported for one setting, and a spec that disagrees with the export would score
a different system from the one it names, so that fails at once.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hinglish_search.eval.retrievers import EMBEDDING_CACHE_DIR, EmbeddingRetriever, Unavailable
from hinglish_search.schema import Doc, doc_to_text
from hinglish_search.serve.encoder import DEFAULT_THREADS, MANIFEST_NAME, OnnxEncoder


class OnnxRetriever(EmbeddingRetriever):
    """``model`` is a folder written by ``export.py``."""

    def __init__(
        self,
        name: str,
        model: str | Path,
        query_prompt: str | None = None,
        document_prompt: str | None = None,
        max_seq_length: int | None = None,
        threads: int = DEFAULT_THREADS,
        cache_dir: Path = EMBEDDING_CACHE_DIR,
    ) -> None:
        if not (Path(model) / MANIFEST_NAME).exists():
            raise Unavailable(f"{name} has no export at {model}; run export.py first")
        self._encoder = OnnxEncoder(model, threads=threads)
        manifest = self._encoder.manifest
        requested = {
            "query_prompt": query_prompt,
            "document_prompt": document_prompt,
            "max_seq_length": max_seq_length,
        }
        for field, value in requested.items():
            if value is not None and value != manifest[field]:
                raise ValueError(
                    f"{name}: spec sets {field} to {value!r}, "
                    f"but {model} was exported with {manifest[field]!r}"
                )
        super().__init__(name, self._encoder.query_prompt, self._encoder.document_prompt, cache_dir)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encoder.encode_queries(texts)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encoder.encode_documents(texts)

    def cache_identity(self) -> dict[str, Any]:
        """Checksums stand for the weights, so float and int8 vectors can never mix."""
        manifest = self._encoder.manifest
        return {
            "model": f"{manifest['source_model']}-int8",
            "files": {name: entry["sha256"] for name, entry in manifest["files"].items()},
            "document_prompt": self.document_prompt,
            "max_seq_length": manifest["max_seq_length"],
        }

    def index(self, docs: Sequence[Doc]) -> None:
        super().index(docs)
        texts = [doc_to_text(doc) for doc in docs]
        self.truncated_documents = self._encoder.count_truncated_documents(texts)
