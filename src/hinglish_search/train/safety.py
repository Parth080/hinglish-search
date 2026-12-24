"""Checks that stop a run instead of letting a broken model through.

The failure these guard against is quiet. The EmbeddingGemma 2 card warns that
float16 returns NaN or degraded embeddings without raising an error, and a model
that returns garbage still saves, reloads and ranks. So precision is checked on
the weights, and embeddings are checked wherever they are produced.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class NanEmbeddingError(RuntimeError):
    """A model produced an embedding that cannot be used."""


def check_embeddings(vectors: np.ndarray, where: str) -> None:
    """Raise if any embedding holds NaN or infinity, or is all zeros.

    Zeros count because normalizing a degraded output can hide it: a zero vector
    stays zero, ranks last and raises nothing.
    """
    broken = ~np.isfinite(vectors).all(axis=1) | ~vectors.any(axis=1)
    if broken.any():
        raise NanEmbeddingError(f"{where}: {int(broken.sum())} of {len(vectors)} embeddings broken")


def require_float32(model: nn.Module) -> None:
    """Raise unless every floating-point weight is float32."""
    found = {str(weight.dtype) for weight in model.parameters() if weight.is_floating_point()}
    if found != {str(torch.float32)}:
        raise ValueError(f"training needs float32 weights, found {sorted(found)}")
