"""Training settings, read from ``configs/train.yaml``.

Unknown keys are errors. That matters most for precision: float16 returns NaN or
silently degraded embeddings on EmbeddingGemma 2, so there is no dtype setting and
a stray ``fp16: true`` stops the run instead of being ignored.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from hinglish_search.paths import CONFIGS

TRAIN_CONFIG_PATH = CONFIGS / "train.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HardNegatives(_Strict):
    miners: list[str] = Field(min_length=1)  # spec names in configs/models.yaml
    per_query: int = Field(ge=1)
    depth: int = Field(ge=1)  # how far down each miner's ranking to look


class NanCheck(_Strict):
    every_steps: int = Field(ge=1)
    sample_size: int = Field(ge=1)  # queries and documents, each


class Regression(_Strict):
    tolerance: float = Field(ge=0)  # a larger drop in nDCG@10 is flagged
    nanobeir_datasets: list[str] | None  # None means the whole collection
    # Cut NanoBEIR texts to this many tokens, for base and tuned alike. None is the full
    # serving length, which ran out of memory on a T4.
    english_max_length: int | None = Field(default=None, ge=1)


class TrainConfig(_Strict):
    run_name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    base_model: str  # a spec name in configs/models.yaml
    device: Literal["auto", "cuda", "mps", "cpu"]
    epochs: int = Field(ge=1)
    max_steps: int | None = Field(ge=1)  # stops early when set; None runs every epoch
    batch_size: int = Field(ge=2)  # the batch supplies the negatives, so 1 cannot train
    # Encode the batch in chunks of this size (GradCache). Same loss and negatives as the
    # full batch, far less memory. None encodes the whole batch at once.
    loss_mini_batch_size: int | None = Field(default=None, ge=1)
    learning_rate: float = Field(gt=0)
    warmup_ratio: float = Field(ge=0, lt=1)
    seed: int
    logging_steps: int = Field(ge=1)
    train_max_seq_length: int = Field(ge=8)
    selection_metric: Literal["mrr", "ndcg", "top1"]
    encode_batch_size: int = Field(ge=1)
    hard_negatives: HardNegatives
    nan_check: NanCheck
    regression: Regression


def load_train_config(path: str | Path = TRAIN_CONFIG_PATH) -> TrainConfig:
    with open(path, encoding="utf-8") as handle:
        return TrainConfig.model_validate(yaml.safe_load(handle))


@dataclass(frozen=True)
class Prompts:
    """The text a model expects before a query and before a document."""

    query: str
    document: str

    @classmethod
    def from_spec(cls, spec: Mapping[str, Any]) -> Prompts:
        return cls(spec.get("query_prompt") or "", spec.get("document_prompt") or "")
