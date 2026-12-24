import re
from pathlib import Path

import pytest
import yaml

from hinglish_search.eval.retrievers import (
    BM25Retriever,
    DenseRetriever,
    GoogleRetriever,
    HybridRetriever,
    OpenAIRetriever,
    TranslatorNotConfigured,
    build_retriever,
)
from hinglish_search.eval.specs import API_KINDS, SPECS_PATH, get_spec, load_specs

REQUIRED_MODELS = {
    "intfloat/multilingual-e5-small",
    "BAAI/bge-m3",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "Qwen/Qwen3-Embedding-0.6B",
    "hotchpotch/bekko-embedding-v1-a25m",
    "google/embeddinggemma-2",
    "eulogik/bharat-embed-270m-gemma2",
    "geevec-ai/geevec-embeddings-1.0-lite",
    "l3cube-pune/hing-roberta-mixed",
    "anuragwagh0/hinglish-minilm",
    "text-embedding-3-large",
    "text-embedding-3-small",
    "gemini-embedding-001",
    "gemini-embedding-2",
}

GEMMA_QUERY = "task: search result | query: "
GEMMA_DOCUMENT = "title: none | text: "
# Query prompt, document prompt, from the research brief with its verdict's corrections.
EXACT_PROMPTS = {
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
    "BAAI/bge-m3": ("", ""),
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": ("", ""),
    "Qwen/Qwen3-Embedding-0.6B": (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
        "",
    ),
    "hotchpotch/bekko-embedding-v1-a25m": ("", ""),
    "google/embeddinggemma-2": (GEMMA_QUERY, GEMMA_DOCUMENT),
    "eulogik/bharat-embed-270m-gemma2": (GEMMA_QUERY, GEMMA_DOCUMENT),
    "geevec-ai/geevec-embeddings-1.0-lite": (
        "Instruct: Given a question, retrieve passages that answer the question.\nQuery: ",
        "",
    ),
    "l3cube-pune/hing-roberta-mixed": ("", ""),
    "anuragwagh0/hinglish-minilm": ("", ""),
    "text-embedding-3-large": ("", ""),
    "text-embedding-3-small": ("", ""),
    "gemini-embedding-001": ("", ""),
    "gemini-embedding-2": (GEMMA_QUERY, GEMMA_DOCUMENT),
}


def by_model() -> dict[str, dict]:
    return {spec["model"]: spec for spec in load_specs() if "model" in spec}


def write_specs(tmp_path: Path, specs: list[dict]) -> Path:
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(specs), encoding="utf-8")
    return path


def bm25_spec(name: str = "w", **extra: object) -> dict:
    return {"name": name, "kind": "bm25", "analyzer": "word", "open_weight": True, **extra}


def test_every_required_system_is_configured() -> None:
    names = {spec["name"] for spec in load_specs()}
    assert REQUIRED_MODELS <= set(by_model())
    assert {"bm25-word", "bm25-char"} <= names


@pytest.mark.parametrize(("model", "prompts"), EXACT_PROMPTS.items())
def test_prompts_are_exact(model: str, prompts: tuple[str, str]) -> None:
    spec = by_model()[model]
    assert (spec["query_prompt"], spec["document_prompt"]) == prompts


def test_every_spec_says_whether_its_weights_are_open() -> None:
    for spec in load_specs():
        assert isinstance(spec["open_weight"], bool)


def test_api_models_are_closed_and_everything_else_listed_is_open() -> None:
    for spec in load_specs():
        assert spec["open_weight"] is (spec["kind"] not in API_KINDS), spec["name"]


def test_no_cohere_model_is_configured() -> None:
    for spec in load_specs():
        for value in spec.values():
            text = str(value).lower()
            assert "cohere" not in text, spec["name"]
            assert not re.search(r"\bembed-(english|multilingual|v\d)", text), spec["name"]


def test_the_config_says_why_cohere_is_absent() -> None:
    raw = SPECS_PATH.read_text(encoding="utf-8")
    assert "Cohere is absent on purpose" in raw
    assert "benchmarking" in raw


@pytest.mark.parametrize(
    "field",
    [
        {"model": "embed-v4.0"},
        {"model": "embed-multilingual-v3.0"},
        {"model": "embed-english-v3.0"},
        {"model": "cohere/embed-v5.0-pro"},
        {"provider": "Cohere"},
    ],
)
def test_adding_a_cohere_model_stops_the_load(tmp_path: Path, field: dict) -> None:
    path = write_specs(tmp_path, [bm25_spec(**field)])
    with pytest.raises(ValueError, match="Cohere"):
        load_specs(path)


def test_cohere_check_leaves_other_embed_models_alone() -> None:
    assert by_model()["eulogik/bharat-embed-270m-gemma2"]


def test_an_api_spec_marked_open_is_refused(tmp_path: Path) -> None:
    spec = {"name": "o", "kind": "openai", "model": "m", "open_weight": True}
    with pytest.raises(ValueError, match="open_weight must be false"):
        load_specs(write_specs(tmp_path, [spec]))


def test_a_hybrid_on_an_api_cannot_be_marked_open(tmp_path: Path) -> None:
    closed = {"name": "api", "kind": "openai", "model": "m", "open_weight": False}
    hybrid = {"name": "h", "kind": "hybrid", "first": "w", "second": "api", "open_weight": True}
    with pytest.raises(ValueError, match="open_weight must be false"):
        load_specs(write_specs(tmp_path, [bm25_spec(), closed, hybrid]))


def test_open_weight_must_be_a_real_boolean(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="open_weight"):
        load_specs(write_specs(tmp_path, [bm25_spec(open_weight="yes")]))


def test_a_spec_with_no_open_weight_field_is_refused(tmp_path: Path) -> None:
    spec = {"name": "w", "kind": "bm25"}
    with pytest.raises(ValueError, match="open_weight"):
        load_specs(write_specs(tmp_path, [spec]))


def test_duplicate_names_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        load_specs(write_specs(tmp_path, [bm25_spec(), bm25_spec()]))


def test_a_reference_to_an_unknown_spec_is_refused(tmp_path: Path) -> None:
    hybrid = {"name": "h", "kind": "hybrid", "first": "w", "second": "gone", "open_weight": True}
    with pytest.raises(ValueError, match="gone"):
        load_specs(write_specs(tmp_path, [bm25_spec(), hybrid]))


def test_names_are_safe_as_file_names() -> None:
    for spec in load_specs():
        assert re.fullmatch(r"[a-z0-9._-]+", spec["name"]), spec["name"]


def test_references_become_whole_specs() -> None:
    hybrid = get_spec("hybrid-bm25-char-embeddinggemma-2")
    assert hybrid["first"]["analyzer"] == "char"
    assert hybrid["second"]["model"] == "google/embeddinggemma-2"
    assert hybrid["open_weight"] is True


def test_get_spec_names_what_exists_when_it_fails() -> None:
    with pytest.raises(KeyError, match="bm25-word"):
        get_spec("nope")


def test_fill_mask_model_uses_mean_pooling() -> None:
    assert by_model()["l3cube-pune/hing-roberta-mixed"]["pooling"] == "mean"


def test_geevec_runs_no_repository_code() -> None:
    spec = by_model()["geevec-ai/geevec-embeddings-1.0-lite"]
    assert spec["loader"] == "geevec-plain"
    assert "trust_remote_code" not in spec


def test_no_spec_turns_on_remote_code() -> None:
    assert "trust_remote_code" not in SPECS_PATH.read_text(encoding="utf-8")


def test_gemma_models_load_text_only() -> None:
    for model in ("google/embeddinggemma-2", "eulogik/bharat-embed-270m-gemma2"):
        assert by_model()[model]["config_kwargs"] == {"vision_config": None, "audio_config": None}


def test_gemma_sets_its_length_because_the_repository_does_not() -> None:
    assert by_model()["google/embeddinggemma-2"]["max_seq_length"] == 8192


def test_every_local_model_states_its_length_and_revision() -> None:
    for spec in load_specs():
        if spec["kind"] == "dense":
            assert spec["max_seq_length"] > 0, spec["name"]
            if spec["model"].startswith("models/"):
                # A folder we trained has no hub commit; its weights are fingerprinted instead.
                assert "revision" not in spec, spec["name"]
                assert spec.get("baseline") is False, spec["name"]
            else:
                assert re.fullmatch(r"[0-9a-f]{40}", spec["revision"]), spec["name"]


def test_gemini_task_types_match_each_model() -> None:
    first = by_model()["gemini-embedding-001"]
    assert first["query_task_type"] == "RETRIEVAL_QUERY"
    assert first["document_task_type"] == "RETRIEVAL_DOCUMENT"
    second = by_model()["gemini-embedding-2"]
    assert "query_task_type" not in second
    assert "document_task_type" not in second


def test_unlicensed_model_is_marked() -> None:
    assert by_model()["anuragwagh0/hinglish-minilm"]["licence"] == "none declared"


def test_every_spec_builds_without_loading_a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    # A field the constructor does not know, such as a typo, fails here.
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    expected = {
        "bm25": BM25Retriever,
        "dense": DenseRetriever,
        "openai": OpenAIRetriever,
        "google": GoogleRetriever,
        "hybrid": HybridRetriever,
    }
    for spec in load_specs():
        if spec["kind"] == "translate":
            with pytest.raises(TranslatorNotConfigured):
                build_retriever(spec)
            continue
        assert isinstance(build_retriever(spec), expected[spec["kind"]]), spec["name"]
