import json
import os
import subprocess
import sys
import types
from collections.abc import Sequence
from pathlib import Path

import httpx
import numpy as np
import pytest

from hinglish_search.eval import retrievers
from hinglish_search.eval.retrievers import (
    FUSION_DEPTH,
    RRF_CONSTANT,
    BM25Retriever,
    DenseRetriever,
    GoogleRetriever,
    HybridRetriever,
    MissingCredentials,
    OpenAIRetriever,
    Retriever,
    TranslateThenSearch,
    TranslatorNotConfigured,
    Unavailable,
    build_retriever,
    char_terms,
    ollama_translator,
    reciprocal_rank_fusion,
)
from hinglish_search.schema import Doc, doc_to_text


def doc(doc_id: str, title: str, text: str = "shared words for every document here") -> Doc:
    return Doc(
        doc_id=doc_id,
        source_id="s",
        domain="tax",
        lang="en",
        title=title,
        text=text,
        url=f"https://example.gov.in/{doc_id}",
        group_id=doc_id,
        split="train",
    )


CORPUS = [
    doc("refund", "refund status"),
    doc("baggage", "baggage rules"),
    doc("delay", "flight delay"),
    doc("card", "kaise card block"),
    doc("hindi", "आधार कैसे जोड़ें"),
]


def bm25(analyzer: str = "word", docs: Sequence[Doc] = CORPUS) -> BM25Retriever:
    retriever = BM25Retriever("bm25", analyzer)
    retriever.index(docs)
    return retriever


def test_bm25_returns_nothing_for_a_query_sharing_no_term() -> None:
    assert bm25().search(["zzz qqq"], 10) == [[]]


def test_bm25_returns_only_documents_sharing_a_term() -> None:
    assert bm25().search(["refund"], 10) == [["refund"]]


def test_bm25_top_score_is_zero_when_nothing_matches() -> None:
    retriever = bm25()
    scores = retriever.top_scores(["zzz qqq", "refund"])
    assert scores[0] == 0.0
    assert scores[1] > 0


@pytest.mark.parametrize("sharing", [1, 2, 3])
def test_bm25_finds_a_term_however_common_it_is(sharing: int) -> None:
    # With the library's own idf, a term in exactly half the documents scores zero and
    # one in most documents scores below zero, so a real match would vanish.
    docs = [doc(f"has-{n}", "refund", "alpha") for n in range(sharing)]
    docs += [doc(f"not-{n}", "other", "beta") for n in range(4 - sharing)]
    assert sorted(bm25(docs=docs).search(["refund"], 10)[0]) == sorted(
        d.doc_id for d in docs[:sharing]
    )


def test_bm25_matches_on_a_two_document_corpus() -> None:
    docs = [doc("match", "refund status"), doc("other", "baggage rules")]
    assert bm25(docs=docs).search(["refund"], 10) == [["match"]]


def test_bm25_breaks_ties_on_doc_id_whatever_the_input_order() -> None:
    same = [doc("b", "refund"), doc("a", "refund"), doc("c", "refund"), doc("z", "other")]
    assert bm25(docs=same).search(["refund"], 10) == [["a", "b", "c"]]


def test_bm25_respects_k() -> None:
    assert len(bm25().search(["shared words"], 2)[0]) == 2


def test_bm25_ranks_the_better_match_first() -> None:
    docs = [
        doc("twice", "refund refund", "plain words here"),
        doc("once", "refund", "plain words here too"),
        doc("none", "other", "plain words here again"),
    ]
    assert bm25(docs=docs).search(["refund"], 10) == [["twice", "once"]]


def test_word_analyzer_misses_a_spelling_variant_that_char_catches() -> None:
    assert bm25("word").search(["kese"], 10) == [[]]
    assert bm25("char").search(["kese"], 10)[0][0] == "card"


def test_char_terms_mark_token_edges() -> None:
    assert char_terms("ab") == ["<ab", "ab>", "<ab>"]


def test_char_terms_keep_devanagari_vowel_signs() -> None:
    terms = char_terms("आधार")
    assert "आधा" in terms
    assert "धार>" in terms


def test_bm25_searches_devanagari() -> None:
    assert bm25("word").search(["आधार"], 10) == [["hindi"]]
    assert bm25("char").search(["आधार"], 10)[0][0] == "hindi"


def test_bm25_indexes_title_and_text() -> None:
    docs = [doc("a", "title only", "body word"), doc("b", "other", "more text")]
    assert bm25(docs=docs).search(["body"], 10) == [["a"]]
    assert bm25(docs=docs).search(["title"], 10) == [["a"]]


def test_searching_before_indexing_fails() -> None:
    with pytest.raises(RuntimeError, match="index"):
        BM25Retriever("b").search(["q"], 1)
    with pytest.raises(RuntimeError, match="index"):
        DenseRetriever("d", "m", "", "").search(["q"], 1)


class FakeTokenizer:
    def __call__(self, texts: list[str], truncation: bool) -> dict[str, list[list[str]]]:
        assert truncation is False
        return {"input_ids": [text.split() for text in texts]}


class FakeEncoder:
    """Maps each word to one axis, so a query lands on documents sharing its words."""

    def __init__(self, max_seq_length: int | None = 16) -> None:
        self.calls: list[dict] = []
        self.max_seq_length = max_seq_length
        self.tokenizer = FakeTokenizer()

    def encode(self, texts: list[str], **options: object) -> np.ndarray:
        self.calls.append({"texts": texts, **options})
        vectors = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.split():
                vectors[row, sum(word.encode()) % 256] += 1.0
        return vectors


def dense(
    tmp_path: Path, encoder: FakeEncoder | None = None, **settings: object
) -> tuple[DenseRetriever, FakeEncoder]:
    options = {"model": "org/model", "query_prompt": "query: ", "document_prompt": "passage: "}
    retriever = DenseRetriever("dense", cache_dir=tmp_path, **(options | settings))
    used = encoder or FakeEncoder()
    retriever._load_encoder = lambda: used
    return retriever, used


def test_dense_applies_the_exact_prompts_with_normalization(tmp_path: Path) -> None:
    retriever, encoder = dense(tmp_path)
    retriever.index(CORPUS)
    retriever.search(["refund"], 1)
    document_call, query_call = encoder.calls
    assert document_call["prompt"] == "passage: "
    assert query_call["prompt"] == "query: "
    assert query_call["texts"] == ["refund"]
    assert document_call["normalize_embeddings"] is True
    assert query_call["normalize_embeddings"] is True
    assert sorted(document_call["texts"]) == sorted(doc_to_text(d) for d in CORPUS)


def test_dense_passes_an_empty_prompt_rather_than_no_prompt(tmp_path: Path) -> None:
    # None would let a prompt saved in the model repository apply without notice.
    retriever, encoder = dense(tmp_path, query_prompt="", document_prompt="")
    retriever.index(CORPUS)
    assert encoder.calls[0]["prompt"] == ""


def test_dense_passes_truncate_dim(tmp_path: Path) -> None:
    retriever, encoder = dense(tmp_path, truncate_dim=128)
    retriever.index(CORPUS)
    assert encoder.calls[0]["truncate_dim"] == 128


def test_dense_ranks_by_cosine_and_returns_doc_ids(tmp_path: Path) -> None:
    retriever, _ = dense(tmp_path, query_prompt="", document_prompt="")
    retriever.index(CORPUS)
    ranked = retriever.search(["refund status"], 2)[0]
    assert ranked[0] == "refund"
    assert len(ranked) == 2


def test_dense_top_score_is_the_best_cosine(tmp_path: Path) -> None:
    docs = [doc("same", "refund", "status"), doc("far", "other", "words")]
    retriever, _ = dense(tmp_path, query_prompt="", document_prompt="")
    retriever.index(docs)
    assert retriever.top_scores(["refund status"]) == pytest.approx([1.0])


def test_dense_scales_vectors_to_unit_length_itself(tmp_path: Path) -> None:
    retriever, _ = dense(tmp_path)
    retriever.index(CORPUS)
    assert np.linalg.norm(retriever._doc_vectors, axis=1) == pytest.approx(1.0)


def test_dense_breaks_ties_on_doc_id(tmp_path: Path) -> None:
    same = [doc("b", "same"), doc("a", "same"), doc("c", "same")]
    retriever, _ = dense(tmp_path)
    retriever.index(same)
    assert retriever.search(["same"], 3) == [["a", "b", "c"]]


def test_document_vectors_are_cached_on_disk(tmp_path: Path) -> None:
    first, first_encoder = dense(tmp_path)
    first.index(CORPUS)
    assert len(list(tmp_path.glob("*.npy"))) == 1
    assert len(first_encoder.calls) == 1

    second, second_encoder = dense(tmp_path)
    second.index(CORPUS)
    assert second_encoder.calls == []
    assert second.search(["refund"], 5) == first.search(["refund"], 5)


def test_cache_leaves_no_partial_file(tmp_path: Path) -> None:
    retriever, _ = dense(tmp_path)
    retriever.index(CORPUS)
    assert not list(tmp_path.glob("*.partial"))


@pytest.mark.parametrize(
    "change",
    [
        {"model": "org/other-model"},
        {"document_prompt": "title: none | text: "},
        {"truncate_dim": 64},
        {"max_seq_length": 128},
        {"pooling": "mean"},
        {"revision": "abc123"},
        {"config_kwargs": {"vision_config": None}},
    ],
)
def test_cache_is_not_shared_across_settings_that_change_vectors(
    tmp_path: Path, change: dict
) -> None:
    dense(tmp_path)[0].index(CORPUS)
    retriever, encoder = dense(tmp_path, **change)
    retriever.index(CORPUS)
    assert len(encoder.calls) == 1


def test_cache_is_shared_when_only_the_query_prompt_changes(tmp_path: Path) -> None:
    dense(tmp_path)[0].index(CORPUS)
    retriever, encoder = dense(tmp_path, query_prompt="other: ")
    retriever.index(CORPUS)
    assert encoder.calls == []


@pytest.mark.parametrize(
    "corpus",
    [
        CORPUS[:-1],
        [*CORPUS[:-1], doc("hindi", "changed title")],
        [*CORPUS[:-1], CORPUS[-1].model_copy(update={"text": "changed text in the body"})],
    ],
)
def test_cache_is_not_shared_across_corpora(tmp_path: Path, corpus: list[Doc]) -> None:
    dense(tmp_path)[0].index(CORPUS)
    retriever, encoder = dense(tmp_path)
    retriever.index(corpus)
    assert len(encoder.calls) == 1


def test_cache_ignores_document_order(tmp_path: Path) -> None:
    dense(tmp_path)[0].index(CORPUS)
    retriever, encoder = dense(tmp_path)
    retriever.index(list(reversed(CORPUS)))
    assert encoder.calls == []


def test_retraining_a_local_model_in_place_invalidates_the_cache(tmp_path: Path) -> None:
    folder = tmp_path / "model"
    folder.mkdir()
    weights = folder / "model.safetensors"
    weights.write_bytes(b"old weights")
    cache = tmp_path / "cache"

    dense(cache, model=str(folder))[0].index(CORPUS)
    weights.write_bytes(b"new weights!")
    retriever, encoder = dense(cache, model=str(folder))
    retriever.index(CORPUS)
    assert len(encoder.calls) == 1


class BrokenEncoder(FakeEncoder):
    def __init__(self, broken: np.ndarray) -> None:
        super().__init__()
        self.broken = broken

    def encode(self, texts: list[str], **options: object) -> np.ndarray:
        return self.broken


@pytest.mark.parametrize(
    "broken",
    [
        np.full((5, 4), np.nan),
        np.full((5, 4), np.inf),
        np.zeros((5, 4)),  # an all-zero vector cannot be scaled
        np.ones((4, 4)),  # one row short
        np.ones((1, 4)),  # what an aggregating API would return
        np.ones(4),
    ],
)
def test_a_broken_embedding_fails_the_run_and_is_not_cached(
    tmp_path: Path, broken: np.ndarray
) -> None:
    retriever, _ = dense(tmp_path, encoder=BrokenEncoder(broken))
    with pytest.raises(ValueError, match="embedding"):
        retriever.index(CORPUS)
    assert not list(tmp_path.glob("*.npy"))


def test_dense_counts_documents_over_the_limit_with_the_prompt_included(tmp_path: Path) -> None:
    docs = [doc("short", "one", "two three"), doc("long", "one", "two three four")]
    # "passage: one\ntwo three" is four tokens, and the longer one is five.
    retriever, _ = dense(tmp_path, encoder=FakeEncoder(max_seq_length=4))
    retriever.index(docs)
    assert retriever.truncated_documents == 1


def test_truncation_is_counted_on_a_cached_run_too(tmp_path: Path) -> None:
    docs = [doc("long", "one", "two three four")]
    dense(tmp_path, encoder=FakeEncoder(max_seq_length=2))[0].index(docs)
    retriever, _ = dense(tmp_path, encoder=FakeEncoder(max_seq_length=2))
    retriever.index(docs)
    assert retriever.truncated_documents == 1


def test_no_limit_means_nothing_counted_as_truncated(tmp_path: Path) -> None:
    retriever, _ = dense(tmp_path, encoder=FakeEncoder(max_seq_length=None))
    retriever.index(CORPUS)
    assert retriever.truncated_documents == 0


@pytest.fixture(scope="module")
def tiny_fill_mask_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A real, tiny BERT saved the way a fill-mask repository is, with no ST config."""
    import torch
    from transformers import BertConfig, BertForMaskedLM, BertTokenizer

    folder = tmp_path_factory.mktemp("fill-mask")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "refund", "kab", "flight", "card"]
    (folder / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    BertTokenizer(vocab=str(folder / "vocab.txt")).save_pretrained(folder)
    torch.manual_seed(13)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=16,
    )
    BertForMaskedLM(config).save_pretrained(folder)
    return folder


def test_mean_pooling_path_loads_a_fill_mask_model_and_averages_tokens(
    tiny_fill_mask_model: Path, tmp_path: Path
) -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer

    retriever = DenseRetriever(
        "tiny",
        str(tiny_fill_mask_model),
        "",
        "",
        max_seq_length=8,
        pooling="mean",
        cache_dir=tmp_path,
    )
    # Different lengths in one batch, so padding must stay out of the average.
    texts = ["refund", "refund kab flight card"]
    vectors = retriever.embed_queries(texts)

    tokenizer = AutoTokenizer.from_pretrained(tiny_fill_mask_model)
    model = AutoModel.from_pretrained(tiny_fill_mask_model).eval()
    for row, text in enumerate(texts):
        with torch.no_grad():
            hidden = model(**tokenizer(text, return_tensors="pt")).last_hidden_state[0]
        expected = torch.nn.functional.normalize(hidden.mean(dim=0), dim=0).numpy()
        assert vectors[row] == pytest.approx(expected, abs=1e-5)


def test_real_model_keeps_float32_and_the_length_limit(
    tiny_fill_mask_model: Path, tmp_path: Path
) -> None:
    import torch

    built = DenseRetriever(
        "tiny",
        str(tiny_fill_mask_model),
        "",
        "",
        max_seq_length=8,
        pooling="mean",
        cache_dir=tmp_path,
    )._load_encoder()
    assert next(built.parameters()).dtype == torch.float32
    assert built.max_seq_length == 8


def test_real_model_counts_truncation_and_shortens_dimensions(
    tiny_fill_mask_model: Path, tmp_path: Path
) -> None:
    retriever = DenseRetriever(
        "tiny",
        str(tiny_fill_mask_model),
        "",
        "",
        max_seq_length=4,
        truncate_dim=6,
        pooling="mean",
        cache_dir=tmp_path,
    )
    docs = [doc("long", "refund kab flight card", "card card card"), doc("short", "kab", "card")]
    retriever.index(docs)
    assert retriever.truncated_documents == 1
    assert retriever._doc_vectors.shape == (2, 6)
    assert np.linalg.norm(retriever._doc_vectors, axis=1) == pytest.approx(1.0)


def test_unknown_loader_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown loader"):
        DenseRetriever("d", "m", "", "", loader="nope", cache_dir=tmp_path)._load_encoder()


def test_torch_stays_out_of_a_bm25_run() -> None:
    code = (
        "import sys, hinglish_search.eval.retrievers as r\n"
        "r.BM25Retriever('b')\n"
        "assert 'torch' not in sys.modules and 'sentence_transformers' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env=os.environ, timeout=60)


def openai_retriever(
    tmp_path: Path, handler, monkeypatch: pytest.MonkeyPatch, **settings: object
) -> OpenAIRetriever:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    naps: list[float] = settings.pop("naps", [])  # type: ignore[assignment]
    return OpenAIRetriever(
        "openai",
        "text-embedding-3-small",
        settings.pop("query_prompt", ""),  # type: ignore[arg-type]
        settings.pop("document_prompt", ""),  # type: ignore[arg-type]
        cache_dir=tmp_path,
        transport=httpx.MockTransport(handler),
        sleep=naps.append,
        **settings,
    )


def openai_handler(seen: list[httpx.Request]):
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        inputs = json.loads(request.content)["input"]
        rows = [{"index": i, "embedding": [1.0 + i, 1.0]} for i in range(len(inputs))]
        return httpx.Response(200, json={"data": list(reversed(rows))})

    return handle


def test_openai_needs_its_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingCredentials, match="OPENAI_API_KEY"):
        OpenAIRetriever("o", "text-embedding-3-small", "", "", cache_dir=tmp_path)


def test_a_blank_key_counts_as_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "  ")
    with pytest.raises(MissingCredentials):
        OpenAIRetriever("o", "text-embedding-3-small", "", "", cache_dir=tmp_path)


def test_google_needs_its_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(MissingCredentials, match="GEMINI_API_KEY"):
        GoogleRetriever("g", "gemini-embedding-2", "", "", cache_dir=tmp_path)


def test_openai_request_shape_and_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[httpx.Request] = []
    retriever = openai_retriever(
        tmp_path, openai_handler(seen), monkeypatch, dimensions=256, document_prompt="doc: "
    )
    vectors = retriever.embed_documents(["first", "second"])

    assert str(seen[0].url) == retrievers.OPENAI_URL
    assert seen[0].headers["authorization"] == "Bearer test-openai-key"
    body = json.loads(seen[0].content)
    assert body == {
        "model": "text-embedding-3-small",
        "input": ["doc: first", "doc: second"],
        "dimensions": 256,
    }
    # The reply came back reversed, so the index field must restore the order.
    assert vectors == [[1.0, 1.0], [2.0, 1.0]]


def test_openai_omits_dimensions_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[httpx.Request] = []
    retriever = openai_retriever(tmp_path, openai_handler(seen), monkeypatch)
    retriever.embed_queries(["q"])
    assert "dimensions" not in json.loads(seen[0].content)


def test_api_batches_large_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[httpx.Request] = []
    retriever = openai_retriever(tmp_path, openai_handler(seen), monkeypatch)
    vectors = retriever.embed_documents([f"text {n}" for n in range(130)])
    assert len(vectors) == 130
    assert [len(json.loads(r.content)["input"]) for r in seen] == [64, 64, 2]


def test_api_retries_rate_limits_then_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies = [httpx.Response(429), httpx.Response(503)]
    naps: list[float] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if replies:
            return replies.pop(0)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    retriever = openai_retriever(tmp_path, handle, monkeypatch, naps=naps)
    assert retriever.embed_queries(["q"]) == [[1.0]]
    assert naps == [2.0, 4.0]


def test_api_stops_retrying_and_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429)

    retriever = openai_retriever(tmp_path, handle, monkeypatch)
    with pytest.raises(httpx.HTTPStatusError):
        retriever.embed_queries(["q"])
    assert len(calls) == retrievers.API_ATTEMPTS


def test_api_does_not_retry_a_client_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(400)

    retriever = openai_retriever(tmp_path, handle, monkeypatch)
    with pytest.raises(httpx.HTTPStatusError):
        retriever.embed_queries(["q"])
    assert len(calls) == 1


def test_api_retriever_caches_documents_and_searches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[httpx.Request] = []
    first = openai_retriever(tmp_path, openai_handler(seen), monkeypatch)
    first.index(CORPUS[:2])
    calls_after_first_index = len(seen)
    second = openai_retriever(tmp_path, openai_handler(seen), monkeypatch)
    second.index(CORPUS[:2])
    assert len(seen) == calls_after_first_index
    assert len(second.search(["q"], 2)[0]) == 2


def google_retriever(
    tmp_path: Path,
    handler,
    monkeypatch: pytest.MonkeyPatch,
    model: str = "gemini-embedding-2",
    **kw,
) -> GoogleRetriever:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    return GoogleRetriever(
        "google",
        model,
        kw.pop("query_prompt", ""),
        kw.pop("document_prompt", ""),
        cache_dir=tmp_path,
        transport=httpx.MockTransport(handler),
        **kw,
    )


def google_handler(seen: list[httpx.Request]):
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        count = len(json.loads(request.content)["requests"])
        return httpx.Response(200, json={"embeddings": [{"values": [1.0, 2.0]}] * count})

    return handle


def test_gemini_2_sends_one_request_per_text_and_no_task_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[httpx.Request] = []
    retriever = google_retriever(
        tmp_path,
        google_handler(seen),
        monkeypatch,
        query_prompt="task: search result | query: ",
    )
    vectors = retriever.embed_queries(["one", "two"])

    assert str(seen[0].url).endswith("/models/gemini-embedding-2:batchEmbedContents")
    assert seen[0].headers["x-goog-api-key"] == "test-gemini-key"
    assert "test-gemini-key" not in str(seen[0].url)
    assert json.loads(seen[0].content) == {
        "requests": [
            {
                "model": "models/gemini-embedding-2",
                "content": {"parts": [{"text": "task: search result | query: one"}]},
            },
            {
                "model": "models/gemini-embedding-2",
                "content": {"parts": [{"text": "task: search result | query: two"}]},
            },
        ]
    }
    assert len(vectors) == 2


def test_gemini_001_sends_task_types_by_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[httpx.Request] = []
    retriever = google_retriever(
        tmp_path,
        google_handler(seen),
        monkeypatch,
        model="gemini-embedding-001",
        query_task_type="RETRIEVAL_QUERY",
        document_task_type="RETRIEVAL_DOCUMENT",
        dimensions=768,
    )
    retriever.embed_queries(["q"])
    retriever.embed_documents(["d"])
    query_body, document_body = (json.loads(r.content)["requests"][0] for r in seen)
    assert query_body["taskType"] == "RETRIEVAL_QUERY"
    assert document_body["taskType"] == "RETRIEVAL_DOCUMENT"
    assert query_body["outputDimensionality"] == 768


def test_google_batches_at_the_api_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[httpx.Request] = []
    retriever = google_retriever(tmp_path, google_handler(seen), monkeypatch)
    retriever.embed_documents([f"text {n}" for n in range(101)])
    assert [len(json.loads(r.content)["requests"]) for r in seen] == [100, 1]


def test_a_single_aggregated_embedding_for_many_texts_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [{"values": [1.0, 2.0]}]})

    retriever = google_retriever(tmp_path, handle, monkeypatch)
    with pytest.raises(ValueError, match="expected 2 embeddings"):
        retriever.index(CORPUS[:2])


def test_google_cache_depends_on_the_document_task_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[httpx.Request] = []
    google_retriever(tmp_path, google_handler(seen), monkeypatch).index(CORPUS[:2])
    calls = len(seen)
    typed = google_retriever(
        tmp_path, google_handler(seen), monkeypatch, document_task_type="RETRIEVAL_DOCUMENT"
    )
    typed.index(CORPUS[:2])
    assert len(seen) == calls + 1


def test_rrf_adds_reciprocal_ranks_across_rankings() -> None:
    assert reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]]) == ["a", "c", "b"]


def test_rrf_constant_lets_agreement_outweigh_one_high_rank() -> None:
    # Third in both beats first in one: 2/63 > 1/61. Without the constant, 2/3 < 1/1.
    assert reciprocal_rank_fusion([["x", "y", "both"], ["z", "w", "both"]])[0] == "both"


def test_rrf_breaks_ties_on_doc_id() -> None:
    assert reciprocal_rank_fusion([["b"], ["a"]]) == ["a", "b"]


class Listed(Retriever):
    def __init__(self, ranking: list[str]) -> None:
        self.name = "listed"
        self.ranking = ranking
        self.indexed = 0
        self.asked: list[int] = []

    def index(self, docs: Sequence[Doc]) -> None:
        self.indexed += 1

    def search(self, queries: Sequence[str], k: int) -> list[list[str]]:
        self.asked.append(k)
        return [self.ranking[:k] for _ in queries]


def test_hybrid_fuses_and_cuts_to_k() -> None:
    hybrid = HybridRetriever("h", Listed(["a", "b", "c"]), Listed(["c", "a", "d"]))
    assert hybrid.search(["q1", "q2"], 2) == [["a", "c"], ["a", "c"]]


def test_hybrid_indexes_both_sides() -> None:
    first, second = Listed([]), Listed([])
    HybridRetriever("h", first, second).index(CORPUS)
    assert (first.indexed, second.indexed) == (1, 1)


def test_hybrid_fuses_deep_whatever_k_is() -> None:
    # A shallow fusion would give a different top result at k=1 than at k=200.
    first, second = Listed(["a"]), Listed(["b"])
    HybridRetriever("h", first, second).search(["q"], 1)
    assert first.asked == [FUSION_DEPTH]
    assert second.asked == [FUSION_DEPTH]


def test_hybrid_reaches_below_the_fusion_depth_when_asked() -> None:
    first = Listed([])
    HybridRetriever("h", first, Listed([])).search(["q"], FUSION_DEPTH + 50)
    assert first.asked == [FUSION_DEPTH + 50]


def test_hybrid_keeps_dense_results_when_bm25_finds_nothing() -> None:
    assert HybridRetriever("h", Listed([]), Listed(["a"])).search(["q"], 5) == [["a"]]


def test_hybrid_has_no_thresholdable_score() -> None:
    assert HybridRetriever("h", Listed(["a"]), Listed(["a"])).top_scores(["q"]) is None


class Recording(Retriever):
    def __init__(self) -> None:
        self.name = "recording"
        self.queries: list[str] = []
        self.indexed = False

    def index(self, docs: Sequence[Doc]) -> None:
        self.indexed = True

    def search(self, queries: Sequence[str], k: int) -> list[list[str]]:
        self.queries = list(queries)
        return [["a"]] * len(queries)

    def top_scores(self, queries: Sequence[str]) -> list[float]:
        self.queries = list(queries)
        return [0.5] * len(queries)


def test_translate_then_search_passes_translated_queries_inward() -> None:
    inner = Recording()
    retriever = TranslateThenSearch("t", str.upper, inner)
    retriever.index(CORPUS)
    assert inner.indexed
    assert retriever.search(["mera refund"], 3) == [["a"]]
    assert inner.queries == ["MERA REFUND"]


def test_translate_then_search_scores_the_translation() -> None:
    inner = Recording()
    assert TranslateThenSearch("t", str.upper, inner).top_scores(["q"]) == [0.5]
    assert inner.queries == ["Q"]


def test_ollama_translator_calls_the_local_server_and_trims() -> None:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"response": "  When will my refund arrive?\n"})

    translate = ollama_translator("llama-local", transport=httpx.MockTransport(handle))
    assert translate("mera refund kab aayega") == "When will my refund arrive?"
    assert str(seen[0].url) == "http://localhost:11434/api/generate"
    body = json.loads(seen[0].content)
    assert body["model"] == "llama-local"
    assert body["stream"] is False
    assert "mera refund kab aayega" in body["prompt"]


def test_ollama_translator_surfaces_server_errors() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    with pytest.raises(httpx.HTTPStatusError):
        ollama_translator("m", transport=httpx.MockTransport(handle))("q")


def test_build_retriever_records_the_spec() -> None:
    spec = {"name": "w", "kind": "bm25", "analyzer": "word", "open_weight": True}
    retriever = build_retriever(spec)
    assert isinstance(retriever, BM25Retriever)
    assert retriever.name == "w"
    assert retriever.spec == spec


def test_build_retriever_builds_a_hybrid_from_nested_specs() -> None:
    word = {"name": "w", "kind": "bm25", "analyzer": "word", "open_weight": True}
    char = {"name": "c", "kind": "bm25", "analyzer": "char", "open_weight": True}
    built = build_retriever({"name": "h", "kind": "hybrid", "first": word, "second": char})
    assert isinstance(built, HybridRetriever)
    assert built.first.spec == word
    assert built.second.name == "c"


def test_build_retriever_refuses_an_unknown_kind() -> None:
    with pytest.raises(ValueError, match="unknown retriever kind"):
        build_retriever({"name": "x", "kind": "cohere"})


def test_build_retriever_fails_on_a_misspelled_option() -> None:
    spec = {
        "name": "d",
        "kind": "dense",
        "model": "m",
        "query_prompt": "",
        "document_prompt": "",
        "max_seq_lenght": 128,
    }
    with pytest.raises(TypeError, match="max_seq_lenght"):
        build_retriever(spec)


def test_translate_stays_off_until_a_model_is_named() -> None:
    inner = {"name": "w", "kind": "bm25", "analyzer": "word", "open_weight": True}
    spec = {"name": "t", "kind": "translate", "inner": inner, "translator_model": None}
    with pytest.raises(TranslatorNotConfigured, match="translator_model"):
        build_retriever(spec)


def test_translate_builds_when_a_model_is_named() -> None:
    inner = {"name": "w", "kind": "bm25", "analyzer": "word", "open_weight": True}
    spec = {"name": "t", "kind": "translate", "inner": inner, "translator_model": "local"}
    built = build_retriever(spec)
    assert isinstance(built, TranslateThenSearch)
    assert isinstance(built.inner, BM25Retriever)


def test_missing_setups_share_one_error_type() -> None:
    assert issubclass(MissingCredentials, Unavailable)
    assert issubclass(TranslatorNotConfigured, Unavailable)


def test_onnx_kind_imports_its_module_only_when_used(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeOnnx(Retriever):
        def __init__(self, name: str, model: str) -> None:
            self.name = name
            self.model = model

        def index(self, docs: Sequence[Doc]) -> None: ...

        def search(self, queries: Sequence[str], k: int) -> list[list[str]]:
            return []

    module = types.ModuleType("hinglish_search.serve.onnx_retriever")
    module.OnnxRetriever = FakeOnnx
    monkeypatch.setitem(sys.modules, "hinglish_search.serve.onnx_retriever", module)
    spec = {"name": "o", "kind": "onnx", "model": "models/x", "open_weight": True}
    built = build_retriever(spec)
    assert isinstance(built, FakeOnnx)
    assert built.model == "models/x"
    assert built.spec == spec


def test_retriever_default_has_no_scores() -> None:
    assert Listed(["a"]).top_scores(["q"]) is None


def test_rrf_uses_the_usual_constant() -> None:
    assert RRF_CONSTANT == 60
