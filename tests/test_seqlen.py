"""The length cap must reach the processor, not only the tokenizer."""

from __future__ import annotations

import pytest

from hinglish_search.seqlen import set_max_length


class Module:
    def __init__(self) -> None:
        self.processing_kwargs: dict = {}


class Model:
    def __init__(self, *modules) -> None:
        self.max_seq_length = 8192
        self.modules = list(modules)

    def __iter__(self):
        return iter(self.modules)


def test_the_cap_reaches_every_text_module_and_the_tokenizer():
    first, plain = Module(), object()
    model = Model(first, plain)
    set_max_length(model, 512)
    assert model.max_seq_length == 512
    assert first.processing_kwargs["text"] == {"max_length": 512, "truncation": "longest_first"}


def test_other_text_settings_are_kept():
    module = Module()
    module.processing_kwargs["text"] = {"padding": True}
    set_max_length(Model(module), 256)
    assert module.processing_kwargs["text"] == {
        "padding": True,
        "max_length": 256,
        "truncation": "longest_first",
    }


def test_none_removes_the_cap():
    module = Module()
    model = Model(module)
    set_max_length(model, 512)
    set_max_length(model, None)
    assert "max_length" not in module.processing_kwargs["text"]
    assert model.max_seq_length is None


def test_a_real_processor_model_is_truncated(tmp_path):
    """EmbeddingGemma 2's processor ignored max_seq_length alone (2026-12-09)."""
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "models" / "eg2-hinglish-v1"
    if not folder.exists():
        pytest.skip("no trained EmbeddingGemma 2 model on this machine")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(folder), device="cpu")
    set_max_length(model, 64)
    assert model.preprocess(["word " * 500])["input_ids"].shape[1] == 64
    set_max_length(model, 128)
    assert model.preprocess(["word " * 500])["input_ids"].shape[1] == 128
