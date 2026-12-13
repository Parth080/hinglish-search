"""Loads and validates ``configs/generator.yaml``."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from hinglish_search.paths import CONFIGS

CONFIG_PATH = CONFIGS / "generator.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoiseConfig(_Strict):
    seed: int
    xlit_swap_rate: float = Field(ge=0, le=1)
    typo_rate: float = Field(ge=0, le=1)
    question_mark_keep_rate: float = Field(ge=0, le=1)
    families: dict[str, dict[str, int]]  # a word -> its spellings -> reference counts
    target_only: list[str]  # spellings that may be produced but must never be rewritten


class Reference(_Strict):
    """The shape of real typing, from the MEDIQ style reference."""

    source: str
    queries: int
    median_tokens: float
    p10_tokens: float
    p90_tokens: float
    short_share: float  # 3 tokens or fewer
    long_share: float  # 10 tokens or more
    question_mark_share: float
    mixed_script_share: float


class Limits(_Strict):
    """The numbers that replace the plan's vague "too clean"."""

    max_formal_share: float
    max_question_mark_share: float
    max_mixed_script_share: float
    min_long_share: float
    min_short_share: float
    max_short_share: float
    min_median_tokens: float
    max_median_tokens: float
    max_spelling_distance: float  # mean distance between family spelling tables
    max_mean_overlap: float
    max_copied_phrase_share: float
    max_opening_share: float


class GeneratorConfig(_Strict):
    model: str
    selection: dict[str, object]  # the bake-off's result and licence evidence
    timeout_seconds: float
    max_consecutive_failures: int
    options: dict[str, float | int]  # passed to Ollama unchanged
    style_noise: NoiseConfig
    reference: Reference
    limits: Limits


def load_config(path: Path = CONFIG_PATH) -> GeneratorConfig:
    return GeneratorConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
