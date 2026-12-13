"""Small models and data shared by the serve and demo tests.

``write_word_model`` builds a real ONNX file by hand. Each word owns a fixed vector
and a text's embedding is the sum of its words, so a test can predict every score.
It needs no torch, and it runs through the real tokenizer and ONNX Runtime.

``test_serve_tiny_models.py`` holds the tiny torch models, kept apart so that tests
that need no torch do not pay for importing it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from hinglish_search.schema import Doc, Source
from hinglish_search.serve.encoder import (
    MANIFEST_NAME,
    MODEL_NAME,
    OUTPUT_NAME,
    TOKENIZER_NAME,
    sha256_of,
)

QUERY_TAG = "querytag"
DOCUMENT_TAG = "doctag"

WORDS = {
    "<pad>": [0, 0, 0, 0, 0],
    "<unk>": [0, 0, 0, 0, 0],  # an unknown word adds nothing, so it can match no document
    "refund": [1, 0, 0, 0, 0],
    "kab": [1, 0, 0, 0, 0],
    "flight": [0, 1, 0, 0, 0],
    "cancel": [0, 1, 0, 0, 0],
    "pension": [0, 0, 1, 0, 0],
    QUERY_TAG: [0, 0, 0, 1, 0],
    DOCUMENT_TAG: [0, 0, 0, 0, 1],
}


def _word_graph(table: np.ndarray) -> onnx.ModelProto:
    """input_ids and attention_mask in, masked sum of word vectors out."""
    nodes = [
        helper.make_node("Gather", ["table", "input_ids"], ["vectors"], axis=0),
        helper.make_node("Cast", ["attention_mask"], ["mask"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["mask", "last_axis"], ["mask_3d"]),
        helper.make_node("Mul", ["vectors", "mask_3d"], ["kept"]),
        helper.make_node("ReduceSum", ["kept", "length_axis"], [OUTPUT_NAME], keepdims=0),
    ]
    initializers = [
        numpy_helper.from_array(table.astype(np.float32), "table"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), "last_axis"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "length_axis"),
    ]
    inputs = [
        helper.make_tensor_value_info(name, TensorProto.INT64, ["batch", "length"])
        for name in ("input_ids", "attention_mask")
    ]
    output = helper.make_tensor_value_info(
        OUTPUT_NAME, TensorProto.FLOAT, ["batch", table.shape[1]]
    )
    graph = helper.make_graph(nodes, "word_sum", inputs, [output], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10
    return model


def write_word_model(
    folder: Path,
    words: Mapping[str, Sequence[float]] = WORDS,
    query_prompt: str = f"{QUERY_TAG} ",
    document_prompt: str = f"{DOCUMENT_TAG} ",
    max_seq_length: int = 16,
    padding_side: str = "right",
) -> Path:
    """Write a folder that looks exactly like the output of ``export.py``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    vocab = {word: index for index, word in enumerate(words)}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(folder / TOKENIZER_NAME))

    table = np.array(list(words.values()), dtype=np.float32)
    onnx.save(_word_graph(table), str(folder / MODEL_NAME))

    files = {
        name: {"bytes": (folder / name).stat().st_size, "sha256": sha256_of(folder / name)}
        for name in (MODEL_NAME, TOKENIZER_NAME)
    }
    manifest = {
        "source_model": "word-model",
        "query_prompt": query_prompt,
        "document_prompt": document_prompt,
        "max_seq_length": max_seq_length,
        "padding_side": padding_side,
        "truncation_side": "right",
        "pad_token": "<pad>",
        "pad_token_id": 0,
        "embedding_dim": table.shape[1],
        "model_mb": 0.0,
        "files": files,
    }
    (folder / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def make_doc(doc_id: str, text: str, **overrides: object) -> Doc:
    values = {
        "doc_id": doc_id,
        "source_id": "dgca",
        "domain": "aviation",
        "lang": "en",
        "title": "Question",
        "text": text,
        "url": f"https://www.dgca.gov.in/page/{doc_id}",
        "group_id": doc_id,
        "split": "train",
        "retrieved_on": "2026-10-01",
    }
    return Doc.model_validate(values | overrides)


def make_source(source_id: str, name: str) -> Source:
    return Source(
        source_id=source_id,
        name=name,
        publisher="A public body",
        domain="aviation",
        url=f"https://{source_id}.example/",
        languages=["en"],
        license_class="reproduce-with-attribution",
        license_url=f"https://{source_id}.example/terms",
        license_quote="May be reproduced.",
        attribution=f"Text from {name}, reproduced with acknowledgement.",
        retrieved_on="2026-09-15",
    )
