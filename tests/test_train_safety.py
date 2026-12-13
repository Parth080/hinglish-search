"""The checks that stop a run, and the commands that start one."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn
from typer.testing import CliRunner

from hinglish_search.train import finetune as finetune_module
from hinglish_search.train import prepare as prepare_module
from hinglish_search.train.safety import NanEmbeddingError, check_embeddings, require_float32
from test_train_support import tiny_config


def test_healthy_embeddings_pass():
    check_embeddings(np.array([[0.6, 0.8], [1.0, 0.0]], dtype=np.float32), "here")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_one_broken_value_in_one_row_fails_the_check(bad):
    vectors = np.array([[0.6, 0.8], [bad, 0.0]], dtype=np.float32)
    with pytest.raises(NanEmbeddingError, match="here: 1 of 2"):
        check_embeddings(vectors, "here")


def test_an_all_zero_row_fails_because_normalizing_would_hide_it():
    vectors = np.array([[0.6, 0.8], [0.0, 0.0]], dtype=np.float32)
    with pytest.raises(NanEmbeddingError, match="1 of 2"):
        check_embeddings(vectors, "here")


def test_a_zero_in_a_healthy_row_is_fine():
    check_embeddings(np.array([[1.0, 0.0]], dtype=np.float32), "here")


def test_float32_weights_pass():
    require_float32(nn.Linear(2, 2, dtype=torch.float32))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_any_other_precision_is_refused(dtype):
    with pytest.raises(ValueError, match="float32"):
        require_float32(nn.Linear(2, 2, dtype=dtype))


def test_one_float16_layer_among_float32_is_refused():
    mixed = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2, dtype=torch.float16))
    with pytest.raises(ValueError, match="float16"):
        require_float32(mixed)


def test_integer_weights_are_not_a_precision_problem():
    model = nn.Module()
    model.layer = nn.Linear(2, 2)
    model.counter = nn.Parameter(torch.tensor([1], dtype=torch.long), requires_grad=False)
    require_float32(model)


def test_the_prepare_command_reads_the_config_it_is_given(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(prepare_module, "load_train_config", lambda path: path)
    monkeypatch.setattr(prepare_module, "prepare", lambda config: seen.append(config) or {})
    config_path = tmp_path / "train.yaml"

    outcome = CliRunner().invoke(prepare_module.app, ["--config", str(config_path)])

    assert outcome.exit_code == 0
    assert seen == [config_path]


def test_the_finetune_command_reads_the_config_it_is_given(monkeypatch, tmp_path):
    config = tiny_config()
    monkeypatch.setattr(finetune_module, "load_train_config", lambda path: config)
    monkeypatch.setattr(finetune_module, "finetune", lambda given: {"best_score": 0.5})

    outcome = CliRunner().invoke(finetune_module.app, ["--config", str(tmp_path / "train.yaml")])

    assert outcome.exit_code == 0
    assert '"best_score": 0.5' in outcome.output
