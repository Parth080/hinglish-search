"""Rebuild geevec-lite's general route from stock code, so no repository code runs.

The model card asks for ``trust_remote_code``, which would execute a custom module
from a repository with few users and no stated provenance. That module only adds
LoRA adapters for its ``coding`` and ``reasoning`` routes. On the ``general`` route
they stay off, which leaves a plain Qwen3 model and one linear projection. Those
are saved here as an ordinary sentence-transformers model, once, under the cache.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hinglish_search.paths import CACHE_DIR

PLAIN_MODEL_DIR = CACHE_DIR / "geevec-plain"
WEIGHTS_NAME = "model.safetensors"
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
)
PROJECTION_KEY = "proj_linear.weight"
HIDDEN_SIZE = 1024
OUTPUT_SIZE = 4096

# The repository's own config names its custom classes, so the stock one is spelled out.
QWEN3_CONFIG: dict[str, Any] = {
    "architectures": ["Qwen3Model"],
    "model_type": "qwen3",
    "vocab_size": 151936,
    "hidden_size": HIDDEN_SIZE,
    "intermediate_size": 3072,
    "num_hidden_layers": 12,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "max_position_embeddings": 40960,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-6,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "use_cache": False,
    "tie_word_embeddings": True,
    "use_sliding_window": False,
    "sliding_window": None,
    "max_window_layers": 12,
    "layer_types": ["full_attention"] * 12,
    "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "pad_token_id": 151643,
    "initializer_range": 0.02,
    "dtype": "float32",
}


def plain_state_dict(tensors: Mapping[str, Any]) -> tuple[dict[str, Any], Any]:
    """Split raw weights into the Qwen3 model's tensors and the projection.

    Adapter tensors are dropped, and everything becomes float32.
    """
    base = {
        name.removeprefix("model."): tensor.float()
        for name, tensor in tensors.items()
        if name.startswith("model.") and "lora_" not in name
    }
    return base, tensors[PROJECTION_KEY].float()


def _convert(source: Path, target: Path) -> None:
    """Write a plain sentence-transformers model built from a copy of the repository."""
    import torch
    from safetensors.torch import load_file, save_file
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import (
        Dense,
        Normalize,
        Pooling,
        Transformer,
    )

    stock = target / "stock"
    stock.mkdir(parents=True)
    base, projection = plain_state_dict(load_file(source / WEIGHTS_NAME))
    save_file(base, stock / WEIGHTS_NAME, metadata={"format": "pt"})
    (stock / "config.json").write_text(json.dumps(QWEN3_CONFIG, indent=1), encoding="utf-8")
    for name in TOKENIZER_FILES:
        shutil.copy(source / name, stock / name)

    transformer = Transformer(str(stock), model_kwargs={"dtype": torch.float32})
    pooling = Pooling(HIDDEN_SIZE, pooling_mode="lasttoken")
    dense = Dense(HIDDEN_SIZE, OUTPUT_SIZE, bias=False, activation_function=None)
    with torch.no_grad():
        dense.linear.weight.copy_(projection)
    model = SentenceTransformer(modules=[transformer, pooling, dense, Normalize()], device="cpu")
    model.save_pretrained(str(target / "model"))
    shutil.rmtree(stock)


def plain_model_path(model: str, revision: str | None, cache_dir: Path = PLAIN_MODEL_DIR) -> Path:
    """Return the converted model's folder, converting on first use.

    ``model`` is a Hugging Face id or a folder holding a copy of that repository.
    The download skips Python files, so repository code never reaches the disk.
    """
    source = Path(model)
    target = Path(cache_dir) / (revision or source.name)
    if not target.exists():
        if not source.is_dir():
            from huggingface_hub import snapshot_download

            patterns = [WEIGHTS_NAME, *TOKENIZER_FILES]
            source = Path(snapshot_download(model, revision=revision, allow_patterns=patterns))
        # Build beside the target, so a killed run never looks finished.
        partial = target.with_suffix(".partial")
        shutil.rmtree(partial, ignore_errors=True)
        _convert(source, partial)
        partial.rename(target)
    return target / "model"
