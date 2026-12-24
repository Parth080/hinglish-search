"""The shipped settings load, and settings that would be unsafe are refused."""

from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from hinglish_search.eval.specs import get_spec
from hinglish_search.train.config import (
    TRAIN_CONFIG_PATH,
    Prompts,
    TrainConfig,
    load_train_config,
)


def settings() -> dict:
    return yaml.safe_load(TRAIN_CONFIG_PATH.read_text(encoding="utf-8"))


def test_the_shipped_config_loads():
    assert load_train_config().run_name


def test_the_default_base_is_embeddinggemma_2_with_its_prompts():
    config = load_train_config()
    assert config.base_model == "embeddinggemma-2"
    spec = get_spec(config.base_model)
    assert spec["model"] == "google/embeddinggemma-2"
    assert Prompts.from_spec(spec) == Prompts(
        "task: search result | query: ", "title: none | text: "
    )


def test_the_default_base_loads_text_only():
    config_kwargs = get_spec(load_train_config().base_model)["config_kwargs"]
    assert config_kwargs == {"vision_config": None, "audio_config": None}


def test_the_co_finalist_is_a_spec_that_could_replace_the_base():
    spec = get_spec("geevec-embeddings-1.0-lite")
    assert spec["kind"] == "dense"
    assert spec["max_seq_length"]


def test_the_dense_miner_matches_the_base():
    config = load_train_config()
    assert config.base_model in config.hard_negatives.miners


def test_training_is_shorter_than_serving_for_the_base():
    config = load_train_config()
    assert config.train_max_seq_length < get_spec(config.base_model)["max_seq_length"]


@pytest.mark.parametrize("key", ["fp16", "bf16", "dtype", "torch_dtype", "half_precision"])
def test_there_is_no_way_to_ask_for_another_precision(key):
    with pytest.raises(ValidationError):
        TrainConfig.model_validate(settings() | {key: True})


def test_a_misspelled_nested_setting_is_refused():
    broken = settings()
    broken["hard_negatives"]["per_querry"] = 2
    with pytest.raises(ValidationError):
        TrainConfig.model_validate(broken)


def test_a_batch_of_one_is_refused_because_it_has_no_negatives():
    with pytest.raises(ValidationError):
        TrainConfig.model_validate(settings() | {"batch_size": 1})


@pytest.mark.parametrize("name", ["../other", "a/b", "", ".hidden"])
def test_a_run_name_cannot_leave_the_models_folder(name):
    with pytest.raises(ValidationError):
        TrainConfig.model_validate(settings() | {"run_name": name})


def test_the_selection_metric_must_be_a_real_one():
    with pytest.raises(ValidationError):
        TrainConfig.model_validate(settings() | {"selection_metric": "hit"})


def test_settings_cannot_be_changed_after_loading():
    with pytest.raises(ValidationError):
        load_train_config().epochs = 9


def test_the_spec_decides_the_serving_length_not_this_file():
    assert "serve_max_seq_length" not in settings()
    assert "max_seq_length" not in settings()
