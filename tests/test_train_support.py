"""Small builders shared by the training tests. It holds no tests of its own."""

from __future__ import annotations

from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Normalize, Pooling, Transformer
from transformers import BertConfig, BertModel, BertTokenizer

from hinglish_search.schema import Doc, Qrel, Query, TrainQuery, write_jsonl
from hinglish_search.train.config import (
    HardNegatives,
    NanCheck,
    Regression,
    TrainConfig,
)

_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_VOCABULARY = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ":", *_LETTERS]
_VOCABULARY += [f"##{letter}" for letter in _LETTERS]
HIDDEN_SIZE = 16
TRAIN_LENGTH = 12
SERVE_LENGTH = 32


def make_doc(doc_id: str, text: str, split: str | None = "train", group: str | None = None) -> Doc:
    return Doc(
        doc_id=doc_id,
        source_id="source",
        domain="tax",
        lang="hi" if doc_id.endswith("-hi") else "en",
        title=f"title {doc_id}",
        text=text,
        url=f"https://example.org/{doc_id}",
        group_id=group or doc_id,
        split=split,
    )


def make_query(text: str, doc_id: str) -> TrainQuery:
    return TrainQuery(
        text=text, doc_id=doc_id, style="casual", generator="test", prompt_version="1"
    )


def build_tiny_model(directory: Path) -> str:
    """A random-weight model built offline, small enough to train in a moment."""
    directory.mkdir(parents=True, exist_ok=True)
    vocab_path = directory / "vocab.txt"
    vocab_path.write_text("\n".join(_VOCABULARY), encoding="utf-8")

    weights_dir = directory / "weights"
    config = BertConfig(
        vocab_size=len(_VOCABULARY),
        hidden_size=HIDDEN_SIZE,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=128,
    )
    torch.manual_seed(13)
    BertModel(config).save_pretrained(weights_dir)
    BertTokenizer(vocab_file=str(vocab_path)).save_pretrained(weights_dir)

    modules = [Transformer(str(weights_dir)), Pooling(HIDDEN_SIZE), Normalize()]
    saved = directory / "model"
    SentenceTransformer(modules=modules, device="cpu").save_pretrained(
        str(saved), create_model_card=False
    )
    return str(saved)


def tiny_spec(model_path: str) -> dict:
    return {
        "name": "tiny",
        "kind": "dense",
        "model": model_path,
        "open_weight": True,
        "query_prompt": "query: ",
        "document_prompt": "doc: ",
        "max_seq_length": SERVE_LENGTH,
    }


def tiny_config(**changes) -> TrainConfig:
    settings = {
        "run_name": "tiny-run",
        "base_model": "tiny",
        "device": "cpu",
        "epochs": 1,
        "max_steps": None,
        "batch_size": 2,
        "learning_rate": 1e-3,
        "warmup_ratio": 0.0,
        "seed": 13,
        "logging_steps": 1,
        "train_max_seq_length": TRAIN_LENGTH,
        "selection_metric": "mrr",
        "encode_batch_size": 4,
        "hard_negatives": HardNegatives(miners=["keyword"], per_query=1, depth=10),
        "nan_check": NanCheck(every_steps=1, sample_size=2),
        "regression": Regression(tolerance=0.01, nanobeir_datasets=["msmarco"]),
    }
    return TrainConfig(**(settings | changes))


def write_query_set(directory: Path, split: str | None, doc_id: str, *texts: str) -> None:
    """A query set whose every query is answered by one document."""
    queries = [
        Query(
            query_id=f"{directory.name}-{index}",
            text=text,
            provenance="human",
            author="writer",
            split=split,
        )
        for index, text in enumerate(texts)
    ]
    write_jsonl(directory / "queries.jsonl", queries)
    qrels = [Qrel(query_id=query.query_id, doc_id=doc_id) for query in queries]
    write_jsonl(directory / "qrels.jsonl", qrels)


def write_dev_and_test(directory: Path, doc_id: str, dev_text: str, test_text: str) -> None:
    """A frozen set with one dev query and one test query, both on one document."""
    queries = [
        Query(query_id="dev-1", text=dev_text, provenance="human", author="w", split="dev"),
        Query(query_id="test-1", text=test_text, provenance="human", author="w", split="test"),
    ]
    write_jsonl(directory / "queries.jsonl", queries)
    write_jsonl(
        directory / "qrels.jsonl", [Qrel(query_id=q.query_id, doc_id=doc_id) for q in queries]
    )
