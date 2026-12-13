"""Set how many tokens a sentence-transformers model reads, in a way that actually holds.

``model.max_seq_length = n`` alone is not enough. It sets the tokenizer's
``model_max_length``, but models that ship a processor (EmbeddingGemma 2 ships
``EmbeddingGemma2Processor``) tokenize through the processor, which ignores that
value: a 5,000-token text went through whole. Passing ``max_length`` in each text
module's ``processing_kwargs`` is what the processor obeys, so this sets both.

Found 2026-12-09, after a "512-token" regression check ran out of memory. Until then
``train_max_seq_length`` and every other length setting had no effect on EmbeddingGemma 2.
"""

from __future__ import annotations

from typing import Any


def set_max_length(model: Any, length: int | None) -> None:
    """Make ``model`` read at most ``length`` tokens. None removes the explicit cap."""
    model.max_seq_length = length
    for module in model:
        kwargs = getattr(module, "processing_kwargs", None)
        if not isinstance(kwargs, dict):
            continue
        text = dict(kwargs.get("text") or {})
        if length is None:
            text.pop("max_length", None)
        else:
            text["max_length"] = length
            text.setdefault("truncation", "longest_first")
        kwargs["text"] = text
