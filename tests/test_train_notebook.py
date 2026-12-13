"""The optional Kaggle route is valid, unexecuted and keeps the training rules."""

from __future__ import annotations

import json
import re

import pytest

from hinglish_search.paths import ROOT

NOTEBOOK = ROOT / "notebooks" / "kaggle_t4.ipynb"


@pytest.fixture(scope="module")
def notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def source(cell: dict) -> str:
    return "".join(cell["source"])


def code_cells(notebook: dict) -> list[dict]:
    return [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]


def whole_text(notebook: dict) -> str:
    return "\n".join(source(cell) for cell in notebook["cells"])


def test_it_is_a_current_notebook_with_unique_cell_ids(notebook):
    assert notebook["nbformat"] == 4
    ids = [cell["id"] for cell in notebook["cells"]]
    assert len(ids) == len(set(ids))


def test_it_was_never_executed(notebook):
    for cell in code_cells(notebook):
        assert cell["execution_count"] is None
        assert cell["outputs"] == []


def test_every_code_cell_is_valid_python(notebook):
    for cell in code_cells(notebook):
        lines = [line for line in source(cell).splitlines() if not line.startswith("!")]
        compile("\n".join(lines), cell["id"], "exec")


def test_it_never_turns_on_half_precision(notebook):
    code = "\n".join(source(cell) for cell in code_cells(notebook))
    assert not re.search(r"fp16\s*=\s*True|bf16\s*=\s*True|\.half\(\)|float16", code)


def test_it_says_float32_and_fp16_off_and_times_one_epoch_first(notebook):
    text = whole_text(notebook)
    assert "float32 only, with fp16 off" in text
    assert "Time one epoch first" in text
    assert "seconds_per_step" in text


def test_it_notes_that_local_mps_works_too(notebook):
    assert "Local MPS works too" in whole_text(notebook)


def test_one_gpu_is_chosen_before_torch_loads(notebook):
    code = [source(cell) for cell in code_cells(notebook)]
    pinned = next(i for i, text in enumerate(code) if "CUDA_VISIBLE_DEVICES" in text)
    torch_loads = next(i for i, text in enumerate(code) if "import torch" in text)
    assert pinned < torch_loads


def test_it_publishes_nothing(notebook):
    code = "\n".join(source(cell) for cell in code_cells(notebook))
    assert not re.search(r"push_to_hub|upload|huggingface-cli|kaggle datasets", code)


def test_it_stays_away_from_the_test_split(notebook):
    assert 'split="test"' not in whole_text(notebook)
