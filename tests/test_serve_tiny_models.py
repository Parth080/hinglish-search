"""Tiny sentence-transformers models for the export tests. No network, no real weights.

Each one runs real model code on weights small enough to export in under a second,
and each covers a route that a real candidate takes:

* ``save_tiny_bert``: right padding and mean pooling, like multilingual-e5.
* ``save_tiny_qwen``: left padding, last-token pooling and a projection, like
  geevec-lite.
* ``build_tiny_gemma``: EmbeddingGemma 2's own attention and masks. Its sliding
  window is 4, so the window is active at lengths a test can reach. A real model's
  window is 512, which short test text would never touch.
"""

from __future__ import annotations

from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.base.modules import Dense, Normalize, Transformer
from sentence_transformers.sentence_transformer.modules import Pooling
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast, Qwen3Config, Qwen3Model
from transformers.models.embedding_gemma2.configuration_embedding_gemma2 import (
    EmbeddingGemma2Config,
)
from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model

from hinglish_search.serve.export import load_float_model

SPECIAL_TOKENS = ["<pad>", "<eos>", "<bos>", "<unk>"]
SAMPLE_TEXT = (
    "mera refund kab aayega pan card kho gaya ab kya karu a short document this is long "
    "enough to reach the truncation limit refunds are paid within few working days of "
    "return text so that one needs padding in batch query passage"
)
WORDS = SAMPLE_TEXT.split(" ")
VOCAB_SIZE = len(SPECIAL_TOKENS) + len(WORDS)
MAX_SEQ_LENGTH = 32


def save_tokenizer(folder: Path, padding_side: str = "right") -> None:
    vocab = {word: index for index, word in enumerate(SPECIAL_TOKENS + WORDS)}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="<bos> $A <eos>", special_tokens=[("<bos>", 2), ("<eos>", 1)]
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        padding_side=padding_side,
    ).save_pretrained(folder)


def save_tiny_bert(folder: Path, prompts: dict[str, str] | None = None) -> Path:
    save_tokenizer(folder)
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=MAX_SEQ_LENGTH,
    )
    BertModel(config).save_pretrained(folder)
    transformer = Transformer(str(folder), max_seq_length=MAX_SEQ_LENGTH)
    modules = [transformer, Pooling(16, pooling_mode="mean"), Normalize()]
    saved = folder / "sentence-transformer"
    SentenceTransformer(modules=modules, prompts=prompts or {}, device="cpu").save(str(saved))
    return saved


def save_tiny_qwen(folder: Path, prompts: dict[str, str] | None = None) -> Path:
    save_tokenizer(folder, padding_side="left")
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=VOCAB_SIZE,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=MAX_SEQ_LENGTH,
        use_sliding_window=False,
        layer_types=["full_attention"] * 2,
        pad_token_id=0,
    )
    Qwen3Model(config).save_pretrained(folder)
    transformer = Transformer(str(folder), max_seq_length=MAX_SEQ_LENGTH)
    projection = Dense(16, 10, bias=False, activation_function=torch.nn.Identity())
    modules = [transformer, Pooling(16, pooling_mode="lasttoken"), projection, Normalize()]
    saved = folder / "sentence-transformer"
    SentenceTransformer(modules=modules, prompts=prompts or {}, device="cpu").save(str(saved))
    return saved


def build_tiny_gemma(folder: Path) -> SentenceTransformer:
    """A model in memory. Saving one would need Gemma's image and audio processors too."""
    shell = load_float_model(save_tiny_bert(folder))
    torch.manual_seed(0)
    config = EmbeddingGemma2Config(
        text_config={
            "vocab_size": VOCAB_SIZE,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 6,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "hidden_size_per_layer_input": 16,
            "embedding_dim": 12,
            "sliding_window": 4,
            "global_head_dim": 8,
        },
        vision_config=None,
        audio_config=None,
    )
    config._attn_implementation = "eager"
    shell[0].model = EmbeddingGemma2Model(config).float().eval()
    modules = [shell[0], Pooling(12, pooling_mode="mean"), Normalize()]
    prompts = {"query": "query ", "document": "passage "}
    return SentenceTransformer(modules=modules, prompts=prompts, device="cpu")
