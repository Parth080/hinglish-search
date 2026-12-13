"""The encoder must prompt, truncate, pad and normalize exactly as the model expects."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import hinglish_search.serve.encoder as encoder_module
from hinglish_search.paths import ROOT
from hinglish_search.serve.encoder import (
    MANIFEST_NAME,
    MODEL_NAME,
    OnnxEncoder,
    check_files,
    normalize_rows,
)
from test_serve_helpers import DOCUMENT_TAG, QUERY_TAG, WORDS, write_word_model


def unit(*words: str) -> np.ndarray:
    """The expected embedding: the normalized sum of the words' vectors."""
    total = np.sum([np.array(WORDS[word], dtype=np.float32) for word in words], axis=0)
    return total / np.linalg.norm(total)


@pytest.fixture(scope="module")
def encoder(tmp_path_factory: pytest.TempPathFactory) -> OnnxEncoder:
    return OnnxEncoder(write_word_model(tmp_path_factory.mktemp("model")), threads=1)


def test_query_prompt_is_applied_and_the_result_is_unit_length(encoder: OnnxEncoder) -> None:
    vector = encoder.encode_queries(["refund"])[0]
    assert vector == pytest.approx(unit(QUERY_TAG, "refund"))
    assert np.linalg.norm(vector) == pytest.approx(1.0)


def test_document_prompt_is_applied(encoder: OnnxEncoder) -> None:
    vector = encoder.encode_documents(["refund"])[0]
    assert vector == pytest.approx(unit(DOCUMENT_TAG, "refund"))


def test_documents_come_back_in_input_order_despite_length_sorting(encoder: OnnxEncoder) -> None:
    texts = ["refund kab refund kab", "flight", "pension kab pension"]
    vectors = encoder.encode_documents(texts, batch_size=2)
    expected = [
        unit(DOCUMENT_TAG, "refund", "kab", "refund", "kab"),
        unit(DOCUMENT_TAG, "flight"),
        unit(DOCUMENT_TAG, "pension", "kab", "pension"),
    ]
    assert vectors == pytest.approx(np.array(expected))


def test_padding_does_not_change_an_embedding(encoder: OnnxEncoder) -> None:
    alone = encoder.encode_documents(["flight"])
    padded = encoder.encode_documents(["flight", "refund refund refund refund refund"])
    assert padded[0] == pytest.approx(alone[0])


def test_left_padding_gives_the_same_result(tmp_path: Path) -> None:
    left = OnnxEncoder(write_word_model(tmp_path, padding_side="left"), threads=1)
    assert left.encode_documents(["flight", "refund kab refund"])[0] == pytest.approx(
        unit(DOCUMENT_TAG, "flight")
    )


def test_padding_goes_on_the_side_the_export_recorded(tmp_path: Path) -> None:
    """Models with absolute positions read padded input differently on each side."""
    left = OnnxEncoder(write_word_model(tmp_path, padding_side="left"), threads=1)
    shorter = left._tokenizer.encode_batch(["flight", "refund kab refund"])[0]
    assert shorter.attention_mask == [0, 0, 1]


def test_text_past_the_limit_is_cut(tmp_path: Path) -> None:
    short = OnnxEncoder(write_word_model(tmp_path, max_seq_length=2), threads=1)
    assert short.encode_queries(["refund flight pension"])[0] == pytest.approx(
        unit(QUERY_TAG, "refund")
    )


def test_each_query_runs_alone(encoder: OnnxEncoder, monkeypatch: pytest.MonkeyPatch) -> None:
    """Dynamic quantization depends on batch mates, so a benchmark must mirror the search box."""
    calls: list[int] = []
    real_embed = encoder._embed

    def recording_embed(texts: list[str]) -> np.ndarray:
        calls.append(len(texts))
        return real_embed(texts)

    monkeypatch.setattr(encoder, "_embed", recording_embed)
    encoder.encode_queries(["refund", "flight", "pension"])
    assert calls == [1, 1, 1]


def test_no_queries_gives_an_empty_matrix_of_the_right_width(encoder: OnnxEncoder) -> None:
    assert encoder.encode_queries([]).shape == (0, encoder.dimension)
    assert encoder.encode_documents([]).shape == (0, encoder.dimension)


def test_a_nan_embedding_fails_loudly(tmp_path: Path) -> None:
    broken = {**WORDS, "refund": [float("nan")] * 5}
    with pytest.raises(ValueError, match="NaN"):
        OnnxEncoder(write_word_model(tmp_path, words=broken), threads=1).encode_queries(["refund"])


def test_threads_reach_the_session(tmp_path: Path) -> None:
    encoder = OnnxEncoder(write_word_model(tmp_path), threads=3)
    assert encoder._session.get_session_options().intra_op_num_threads == 3
    assert encoder._session.get_session_options().inter_op_num_threads == 1


def test_token_count_includes_the_prompt(encoder: OnnxEncoder) -> None:
    assert encoder.token_count("refund kab") == 3


def test_normalize_rows_keeps_a_zero_vector_finite() -> None:
    assert normalize_rows(np.zeros((1, 3), dtype=np.float32)) == pytest.approx(np.zeros((1, 3)))


def test_check_files_accepts_an_untouched_folder(tmp_path: Path) -> None:
    check_files(write_word_model(tmp_path))


def test_check_files_rejects_changed_bytes_of_the_same_size(tmp_path: Path) -> None:
    folder = write_word_model(tmp_path)
    data = bytearray((folder / MODEL_NAME).read_bytes())
    data[-1] ^= 1
    (folder / MODEL_NAME).write_bytes(data)
    with pytest.raises(ValueError, match="does not match"):
        check_files(folder)


def test_check_files_rejects_a_missing_file(tmp_path: Path) -> None:
    folder = write_word_model(tmp_path)
    (folder / MODEL_NAME).unlink()
    with pytest.raises(ValueError, match="missing"):
        check_files(folder)


def test_check_files_covers_every_listed_file(tmp_path: Path) -> None:
    folder = write_word_model(tmp_path)
    manifest = json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))
    manifest["files"]["model.onnx.data"] = {"bytes": 1, "sha256": "0"}
    (folder / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        check_files(folder)


WATCH_ONNXRUNTIME_IMPORT = """
import importlib.abc, os, sys

class Watch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "onnxruntime":
            print("telemetry setting at import:", os.environ.get("ORT_DISABLE_TELEMETRY"))
        return None

sys.meta_path.insert(0, Watch())
"""


@pytest.mark.parametrize(
    "statement",
    [
        "import hinglish_search.serve.encoder",
        "import hinglish_search.serve.export",
        "import hinglish_search.serve.latency",
        "import hinglish_search.serve.onnx_retriever",
        f"sys.path.insert(0, {str(ROOT / 'demo')!r}); import app",
    ],
)
def test_telemetry_is_off_before_onnxruntime_is_first_imported(statement: str) -> None:
    """Setting it any later does nothing, so the import order itself is what is tested."""
    environment = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", WATCH_ONNXRUNTIME_IMPORT + statement],
        capture_output=True,
        text=True,
        env=environment,
        check=True,
    )
    assert "telemetry setting at import: 1" in result.stdout


def test_an_explicit_telemetry_choice_is_respected() -> None:
    environment = os.environ | {"ORT_DISABLE_TELEMETRY": "0"}
    code = "import os, hinglish_search.serve; print(os.environ['ORT_DISABLE_TELEMETRY'])"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=environment, check=True
    )
    assert result.stdout.strip() == "0"


def test_the_encoder_imports_nothing_the_demo_does_not_ship() -> None:
    """The Space copies this one file, so a new import here would break it there."""
    allowed = {"__future__", "collections", "hashlib", "json", "pathlib"}
    allowed |= {"numpy", "onnxruntime", "tokenizers"}
    tree = ast.parse(Path(encoder_module.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported <= allowed
