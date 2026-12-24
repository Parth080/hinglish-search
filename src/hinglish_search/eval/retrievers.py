"""Everything the benchmark searches with, behind one small interface.

``Retriever`` is the contract: ``index`` takes documents and ``search`` returns
doc ids, best first. ``build_retriever`` turns a spec from ``configs/models.yaml``
into one. Heavy libraries load on first use, so a BM25 run never waits for torch.

Rules that protect the scores:

* BM25 never returns a document with score zero. Such a document shares no term
  with the query, so ranking it would mean ranking an arbitrary tie. That only
  holds because every term has a positive idf; see ``_PositiveIdfBM25``.
* Other ties break on doc id, so one system always gives one result.
* A NaN embedding, or the wrong number of embeddings, fails the run. A broken
  model would otherwise look like a bad score.
* Every text goes through ``doc_to_text``, so all systems see identical input.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Sequence
from functools import cached_property
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from rank_bm25 import BM25Okapi

from hinglish_search.paths import CACHE_DIR
from hinglish_search.schema import Doc, doc_to_text
from hinglish_search.text import tokenize

EMBEDDING_CACHE_DIR = CACHE_DIR / "embeddings"
CHAR_NGRAM_SIZES = (3, 4, 5)
ENCODE_BATCH_SIZE = 16
RRF_CONSTANT = 60  # the usual value, from the paper that introduced the method
FUSION_DEPTH = 200  # both inputs are fused this deep, whatever k the caller asks for

OPENAI_URL = "https://api.openai.com/v1/embeddings"
GOOGLE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
API_ATTEMPTS = 5
API_BACKOFF_SECONDS = 2.0
API_TIMEOUT_SECONDS = 60.0

OLLAMA_URL = "http://localhost:11434"
OLLAMA_TIMEOUT_SECONDS = 120.0
TRANSLATE_PROMPT = (
    "Translate this Roman-script Hinglish search query into plain English. "
    "Reply with the translation only.\n\nQuery: {query}"
)


class Unavailable(RuntimeError):
    """A retriever cannot run on this machine until someone configures it."""


class MissingCredentials(Unavailable):
    """An API retriever was requested, but its key is not set."""


class TranslatorNotConfigured(Unavailable):
    """Translate-then-search is off until a spec names a local Ollama model."""


class Retriever(ABC):
    """One searchable system. Subclasses set ``name``."""

    name: str
    spec: dict[str, Any] | None = None  # set by build_retriever; the result records it
    truncated_documents: int | None = None  # set by retrievers that can count this

    @abstractmethod
    def index(self, docs: Sequence[Doc]) -> None:
        """Prepare to search these documents."""

    @abstractmethod
    def search(self, queries: Sequence[str], k: int) -> list[list[str]]:
        """Return up to ``k`` doc ids per query, best first."""

    def top_scores(self, queries: Sequence[str]) -> list[float] | None:
        """The best document's score per query, for deciding whether to answer at all.

        Returns None when a retriever has no score worth thresholding.
        """
        return None


def word_terms(text: str) -> list[str]:
    return tokenize(text)


def char_terms(text: str) -> list[str]:
    """Character n-grams inside each token, so spelling variants share terms.

    Token edges are marked, so "kese" and "kaise" meet on the ending "se>".
    """
    terms: list[str] = []
    for token in tokenize(text):
        marked = f"<{token}>"
        for size in CHAR_NGRAM_SIZES:
            terms.extend(marked[start : start + size] for start in range(len(marked) - size + 1))
    return terms


ANALYZERS: dict[str, Callable[[str], list[str]]] = {"word": word_terms, "char": char_terms}


class _PositiveIdfBM25(BM25Okapi):
    """BM25 with Lucene's idf, which is positive for every term.

    The library's idf is zero for a term in exactly half the documents and can go
    negative in a small corpus. A document matching only such terms would score
    zero or less, and the zero-score rule would drop it as if it shared nothing.
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for term, frequency in nd.items():
            self.idf[term] = math.log(1 + (self.corpus_size - frequency + 0.5) / (frequency + 0.5))


class BM25Retriever(Retriever):
    """Keyword search. ``analyzer`` is ``word`` or ``char``."""

    def __init__(self, name: str, analyzer: str = "word") -> None:
        self.name = name
        self._terms = ANALYZERS[analyzer]
        self._doc_ids: list[str] = []
        self._bm25: _PositiveIdfBM25 | None = None

    def index(self, docs: Sequence[Doc]) -> None:
        ordered = sorted(docs, key=lambda doc: doc.doc_id)
        self._doc_ids = [doc.doc_id for doc in ordered]
        self._bm25 = _PositiveIdfBM25([self._terms(doc_to_text(doc)) for doc in ordered])

    def _hits(self, query: str, k: int) -> list[tuple[str, float]]:
        if self._bm25 is None:
            raise RuntimeError(f"{self.name}: call index before search")
        scores = self._bm25.get_scores(self._terms(query))
        best = np.argsort(-scores, kind="stable")[:k]
        return [(self._doc_ids[row], float(scores[row])) for row in best if scores[row] > 0]

    def search(self, queries: Sequence[str], k: int) -> list[list[str]]:
        return [[doc_id for doc_id, _ in self._hits(query, k)] for query in queries]

    def top_scores(self, queries: Sequence[str]) -> list[float]:
        hits = [self._hits(query, 1) for query in queries]
        return [found[0][1] if found else 0.0 for found in hits]


def _unit_vectors(vectors: Any, expected: int) -> np.ndarray:
    """Check embeddings and scale them to length one."""
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != expected:
        raise ValueError(f"expected {expected} embeddings, got an array of shape {matrix.shape}")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(matrix).all() or (norms == 0).any():
        raise ValueError("found a NaN, infinite or empty embedding, so this run is invalid")
    return matrix / norms


def _corpus_hash(ordered_docs: Sequence[Doc]) -> str:
    digest = hashlib.sha256()
    for doc in ordered_docs:
        digest.update(json.dumps([doc.doc_id, doc_to_text(doc)], ensure_ascii=False).encode())
    return digest.hexdigest()


def _local_weights_fingerprint(model: str) -> str | None:
    """Stamp a local model folder, so retraining in place never reuses old vectors.

    A Hugging Face id is fixed by its revision, but ``models/<name>/`` keeps its
    name when a new training run overwrites it.
    """
    folder = Path(model)
    if not folder.is_dir():
        return None
    files = sorted(path for path in folder.rglob("*") if path.is_file())
    stats = [(str(path.relative_to(folder)), *_size_and_time(path)) for path in files]
    return hashlib.sha256(json.dumps(stats).encode()).hexdigest()


def _size_and_time(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


class EmbeddingRetriever(Retriever):
    """Cosine search over unit vectors. Subclasses only turn text into vectors.

    Document vectors are cached on disk under a key built from the model's
    settings and a hash of the corpus, so a rerun costs nothing and any change to
    either starts afresh.
    """

    def __init__(
        self,
        name: str,
        query_prompt: str,
        document_prompt: str,
        cache_dir: Path = EMBEDDING_CACHE_DIR,
    ) -> None:
        self.name = name
        self.query_prompt = query_prompt
        self.document_prompt = document_prompt
        self._cache_dir = Path(cache_dir)
        self._doc_ids: list[str] = []
        self._doc_vectors: np.ndarray | None = None

    @abstractmethod
    def embed_queries(self, texts: Sequence[str]) -> Any:
        """One vector per query, with the query prompt applied."""

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> Any:
        """One vector per document, with the document prompt applied."""

    @abstractmethod
    def cache_identity(self) -> dict[str, Any]:
        """Every setting that changes a document's vector. ``model`` names the file."""

    def _cache_path(self, ordered_docs: Sequence[Doc]) -> Path:
        identity = self.cache_identity()
        settings = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        model = re.sub(r"[^a-z0-9._-]+", "-", str(identity["model"]).lower()).strip("-")[-60:]
        return self._cache_dir / f"{model}-{_corpus_hash(ordered_docs)[:16]}-{settings[:16]}.npy"

    def index(self, docs: Sequence[Doc]) -> None:
        ordered = sorted(docs, key=lambda doc: doc.doc_id)
        self._doc_ids = [doc.doc_id for doc in ordered]
        path = self._cache_path(ordered)
        if path.exists():
            self._doc_vectors = np.load(path)
            return
        texts = [doc_to_text(doc) for doc in ordered]
        self._doc_vectors = _unit_vectors(self.embed_documents(texts), len(texts))
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename, so a killed run can never leave half a file to reuse.
        partial = path.with_suffix(".partial")
        with open(partial, "wb") as handle:
            np.save(handle, self._doc_vectors)
        partial.replace(path)

    def _similarities(self, queries: Sequence[str]) -> np.ndarray:
        if self._doc_vectors is None:
            raise RuntimeError(f"{self.name}: call index before search")
        vectors = _unit_vectors(self.embed_queries(queries), len(queries))
        return vectors @ self._doc_vectors.T

    def search(self, queries: Sequence[str], k: int) -> list[list[str]]:
        best = np.argsort(-self._similarities(queries), axis=1, kind="stable")[:, :k]
        return [[self._doc_ids[column] for column in row] for row in best]

    def top_scores(self, queries: Sequence[str]) -> list[float]:
        return self._similarities(queries).max(axis=1).tolist()


class DenseRetriever(EmbeddingRetriever):
    """A sentence-transformers model with its prompts spelled out.

    Prompts are passed as strings, never by name, so a prompt saved inside a
    model repository can never change what is measured. An empty prompt means
    none.

    ``pooling`` builds the model by hand, for fill-mask checkpoints such as
    ``l3cube-pune/hing-roberta-mixed`` that ship no sentence-transformers setup.
    ``loader="geevec-plain"`` rebuilds geevec-lite from stock code; see ``geevec.py``.
    """

    def __init__(
        self,
        name: str,
        model: str,
        query_prompt: str,
        document_prompt: str,
        max_seq_length: int | None = None,
        truncate_dim: int | None = None,
        pooling: str | None = None,
        loader: str | None = None,
        revision: str | None = None,
        config_kwargs: dict[str, Any] | None = None,
        cache_dir: Path = EMBEDDING_CACHE_DIR,
    ) -> None:
        super().__init__(name, query_prompt, document_prompt, cache_dir)
        self.model = model
        self.max_seq_length = max_seq_length
        self.truncate_dim = truncate_dim
        self.pooling = pooling
        self.loader = loader
        self.revision = revision
        self.config_kwargs = config_kwargs or {}

    def cache_identity(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "revision": self.revision,
            "weights": _local_weights_fingerprint(self.model),
            "document_prompt": self.document_prompt,
            "max_seq_length": self.max_seq_length,
            "truncate_dim": self.truncate_dim,
            "pooling": self.pooling,
            "loader": self.loader,
            "config_kwargs": self.config_kwargs,
        }

    @cached_property
    def _encoder(self) -> Any:
        return self._load_encoder()

    def _load_encoder(self) -> Any:
        """Load in float32: float16 silently degrades EmbeddingGemma 2."""
        import torch
        from sentence_transformers import SentenceTransformer
        from sentence_transformers.sentence_transformer.modules import (
            Normalize,
            Pooling,
            Transformer,
        )

        dtype = {"dtype": torch.float32}
        if self.pooling is not None:
            pinned = {"revision": self.revision} if self.revision else {}
            transformer = Transformer(
                self.model,
                model_kwargs=dtype | pinned,
                config_kwargs=self.config_kwargs | pinned,
                processor_kwargs=dict(pinned),
                max_seq_length=self.max_seq_length,
            )
            pooling = Pooling(transformer.get_embedding_dimension(), pooling_mode=self.pooling)
            built = SentenceTransformer(modules=[transformer, pooling, Normalize()])
            if self.max_seq_length is not None:
                from hinglish_search.seqlen import set_max_length

                set_max_length(built, self.max_seq_length)
            return built

        if self.loader == "geevec-plain":
            from hinglish_search.eval.geevec import plain_model_path

            path, revision = str(plain_model_path(self.model, self.revision)), None
        elif self.loader is None:
            path, revision = self.model, self.revision
        else:
            raise ValueError(f"unknown loader: {self.loader}")

        encoder = SentenceTransformer(
            path, revision=revision, model_kwargs=dtype, config_kwargs=self.config_kwargs
        )
        if self.max_seq_length is not None:
            from hinglish_search.seqlen import set_max_length

            set_max_length(encoder, self.max_seq_length)
        return encoder

    def _encode(self, texts: Sequence[str], prompt: str) -> Any:
        return self._encoder.encode(
            list(texts),
            prompt=prompt,
            batch_size=ENCODE_BATCH_SIZE,
            normalize_embeddings=True,
            truncate_dim=self.truncate_dim,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def embed_queries(self, texts: Sequence[str]) -> Any:
        return self._encode(texts, self.query_prompt)

    def embed_documents(self, texts: Sequence[str]) -> Any:
        return self._encode(texts, self.document_prompt)

    def index(self, docs: Sequence[Doc]) -> None:
        super().index(docs)
        self.truncated_documents = self._count_truncated(docs)

    def _count_truncated(self, docs: Sequence[Doc]) -> int:
        """How many documents exceed the model's limit, so a low limit gets disclosed."""
        limit = self._encoder.max_seq_length
        if limit is None:
            return 0
        texts = [self.document_prompt + doc_to_text(doc) for doc in docs]
        tokens = self._encoder.tokenizer(texts, truncation=False)["input_ids"]
        return sum(len(ids) > limit for ids in tokens)


class ApiRetriever(EmbeddingRetriever):
    """A paid embedding API. For scoring only: rankings must never feed training."""

    key_variable: str
    batch_size: int

    def __init__(
        self,
        name: str,
        model: str,
        query_prompt: str = "",
        document_prompt: str = "",
        dimensions: int | None = None,
        cache_dir: Path = EMBEDDING_CACHE_DIR,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(name, query_prompt, document_prompt, cache_dir)
        self.model = model
        self.dimensions = dimensions
        self._key = os.environ.get(self.key_variable, "").strip()
        if not self._key:
            raise MissingCredentials(f"{model} needs {self.key_variable} in the environment")
        self._http = httpx.Client(timeout=API_TIMEOUT_SECONDS, transport=transport)
        self._sleep = sleep

    @abstractmethod
    def _embed_batch(self, texts: Sequence[str], role: str) -> list[list[float]]:
        """One vector per text. ``role`` is ``query`` or ``document``."""

    def _post(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        """POST JSON, waiting and retrying on rate limits and server errors."""
        for attempt in range(API_ATTEMPTS):
            response = self._http.post(url, headers=headers, json=body)
            if response.status_code != 429 and response.status_code < 500:
                break
            if attempt < API_ATTEMPTS - 1:
                self._sleep(API_BACKOFF_SECONDS * 2**attempt)
        response.raise_for_status()
        return response.json()

    def _embed_all(self, texts: Sequence[str], prompt: str, role: str) -> list[list[float]]:
        prompted = [prompt + text for text in texts]
        vectors: list[list[float]] = []
        for start in range(0, len(prompted), self.batch_size):
            vectors.extend(self._embed_batch(prompted[start : start + self.batch_size], role))
        return vectors

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed_all(texts, self.query_prompt, "query")

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed_all(texts, self.document_prompt, "document")

    def cache_identity(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "dimensions": self.dimensions,
            "document_prompt": self.document_prompt,
        }


class OpenAIRetriever(ApiRetriever):
    """OpenAI embeddings. Queries and documents use the same call."""

    key_variable = "OPENAI_API_KEY"
    batch_size = 64  # the API also caps a request at 300,000 tokens

    def _embed_batch(self, texts: Sequence[str], role: str) -> list[list[float]]:
        body: dict[str, Any] = {"model": self.model, "input": list(texts)}
        if self.dimensions is not None:
            body["dimensions"] = self.dimensions
        headers = {"Authorization": f"Bearer {self._key}"}
        rows = self._post(OPENAI_URL, headers, body)["data"]
        return [row["embedding"] for row in sorted(rows, key=lambda row: row["index"])]


class GoogleRetriever(ApiRetriever):
    """Gemini embeddings, sent as one request per text inside a batch.

    The batch call matters. ``gemini-embedding-2`` turns several inputs in one
    request into a single averaged embedding, and it refuses ``task_type``, so its
    task lives in the prompts instead. ``gemini-embedding-001`` uses the task types.
    """

    key_variable = "GEMINI_API_KEY"
    batch_size = 100  # unverified: the saved docs give no limit and no live call has run

    def __init__(
        self,
        name: str,
        model: str,
        query_prompt: str,
        document_prompt: str,
        query_task_type: str | None = None,
        document_task_type: str | None = None,
        dimensions: int | None = None,
        cache_dir: Path = EMBEDDING_CACHE_DIR,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(
            name, model, query_prompt, document_prompt, dimensions, cache_dir, transport, sleep
        )
        self._task_types = {"query": query_task_type, "document": document_task_type}

    def cache_identity(self) -> dict[str, Any]:
        return super().cache_identity() | {"document_task_type": self._task_types["document"]}

    def _request(self, text: str, task_type: str | None) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": f"models/{self.model}",
            "content": {"parts": [{"text": text}]},
        }
        if task_type is not None:
            request["taskType"] = task_type
        if self.dimensions is not None:
            request["outputDimensionality"] = self.dimensions
        return request

    def _embed_batch(self, texts: Sequence[str], role: str) -> list[list[float]]:
        task_type = self._task_types[role]
        body = {"requests": [self._request(text, task_type) for text in texts]}
        url = f"{GOOGLE_URL}/{self.model}:batchEmbedContents"
        payload = self._post(url, {"x-goog-api-key": self._key}, body)
        return [row["values"] for row in payload["embeddings"]]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]]) -> list[str]:
    """Merge rankings by rank alone, since their raw scores are not comparable."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (RRF_CONSTANT + rank)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


class HybridRetriever(Retriever):
    """Reciprocal rank fusion of two retrievers.

    It has no ``top_scores``. A fused score only restates ranks, so its best value
    is nearly the same for every query and says nothing about whether to answer.
    """

    def __init__(self, name: str, first: Retriever, second: Retriever) -> None:
        self.name = name
        self.first = first
        self.second = second

    def index(self, docs: Sequence[Doc]) -> None:
        self.first.index(docs)
        self.second.index(docs)

    def search(self, queries: Sequence[str], k: int) -> list[list[str]]:
        depth = max(k, FUSION_DEPTH)
        first = self.first.search(queries, depth)
        second = self.second.search(queries, depth)
        return [reciprocal_rank_fusion(pair)[:k] for pair in zip(first, second, strict=True)]


def ollama_translator(
    model: str, url: str = OLLAMA_URL, transport: httpx.BaseTransport | None = None
) -> Callable[[str], str]:
    """A translator backed by a local Ollama server, so no query leaves the machine."""
    client = httpx.Client(timeout=OLLAMA_TIMEOUT_SECONDS, transport=transport)

    def translate(query: str) -> str:
        body = {
            "model": model,
            "prompt": TRANSLATE_PROMPT.format(query=query),
            "stream": False,
            "options": {"temperature": 0},
        }
        response = client.post(f"{url}/api/generate", json=body)
        response.raise_for_status()
        return response.json()["response"].strip()

    return translate


class TranslateThenSearch(Retriever):
    """Translate each query, then search with an inner retriever."""

    def __init__(self, name: str, translator: Callable[[str], str], inner: Retriever) -> None:
        self.name = name
        self.translator = translator
        self.inner = inner

    def index(self, docs: Sequence[Doc]) -> None:
        self.inner.index(docs)

    def _translated(self, queries: Sequence[str]) -> list[str]:
        return [self.translator(query) for query in queries]

    def search(self, queries: Sequence[str], k: int) -> list[list[str]]:
        return self.inner.search(self._translated(queries), k)

    def top_scores(self, queries: Sequence[str]) -> list[float] | None:
        return self.inner.top_scores(self._translated(queries))


# Spec fields that describe a system rather than configure it. Any other field
# reaches a constructor, so a misspelled option fails instead of being ignored.
_DESCRIPTIVE_FIELDS = frozenset({"kind", "open_weight", "baseline", "licence", "notes"})


def _settings(spec: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in spec.items() if key not in _DESCRIPTIVE_FIELDS}


def _build_hybrid(spec: dict[str, Any]) -> Retriever:
    first, second = build_retriever(spec["first"]), build_retriever(spec["second"])
    return HybridRetriever(spec["name"], first, second)


def _build_translate(spec: dict[str, Any]) -> Retriever:
    model = spec.get("translator_model")
    if not model:
        raise TranslatorNotConfigured(f"{spec['name']} needs translator_model set in its spec")
    return TranslateThenSearch(
        spec["name"], ollama_translator(model), build_retriever(spec["inner"])
    )


def _build_onnx(spec: dict[str, Any]) -> Retriever:
    from hinglish_search.serve.onnx_retriever import OnnxRetriever

    return OnnxRetriever(**_settings(spec))


_BUILDERS: dict[str, Callable[[dict[str, Any]], Retriever]] = {
    "bm25": lambda spec: BM25Retriever(**_settings(spec)),
    "dense": lambda spec: DenseRetriever(**_settings(spec)),
    "openai": lambda spec: OpenAIRetriever(**_settings(spec)),
    "google": lambda spec: GoogleRetriever(**_settings(spec)),
    "hybrid": _build_hybrid,
    "translate": _build_translate,
    "onnx": _build_onnx,
}


def build_retriever(spec: dict[str, Any]) -> Retriever:
    """Build the retriever a spec describes. See ``specs.load_specs``."""
    builder = _BUILDERS.get(spec["kind"])
    if builder is None:
        raise ValueError(f"unknown retriever kind: {spec['kind']}")
    retriever = builder(spec)
    retriever.spec = spec
    return retriever
