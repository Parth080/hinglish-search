"""Bounded GPU-only embedding training smoke test; not a final model or benchmark."""

import gc
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

BASE_SHA256 = "a0427f792854a07fa6804101db10de29fdc3d87901c85d7a1f8eed74f91bf803"
QUERY_PROMPT = "task: search result | query: "
DOCUMENT_PROMPT = "title: none | text: "


def validate_payload(train, dev):
    if len(train) != 24 or len(dev) != 6:
        raise ValueError("Smoke input must contain exactly 24 train and 6 dev pairs")
    all_pairs = train + dev
    for row in all_pairs:
        if set(row) != {"source_id", "query", "positive"}:
            raise ValueError("Unexpected smoke input fields")
        if not all(isinstance(row[x], str) and row[x].strip() and len(row[x]) <= 2000 for x in row):
            raise ValueError("Invalid smoke input")
    for key in ("source_id", "query", "positive"):
        if len({r[key].strip().casefold() for r in all_pairs}) != len(all_pairs):
            raise ValueError(f"Repeated {key} in smoke input")


def run(train, dev, base_dir="/models/embeddinggemma-2", output_dir="/models/hinge-smoke-v1"):
    """Run one short epoch on an L4; no model or data downloads are permitted."""
    validate_payload(train, dev)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    import numpy as np
    import torch
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
    from sentence_transformers.sentence_transformer.losses import CachedMultipleNegativesRankingLoss
    from sentence_transformers.training_args import SentenceTransformerTrainingArguments

    from hinglish_search.seqlen import set_max_length

    if not torch.cuda.is_available() or "L4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("The smoke test requires exactly one L4 GPU")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Unexpected GPU count")
    base = Path(base_dir)
    with (base / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != BASE_SHA256:
            raise ValueError("Unexpected base model weights")
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    model = SentenceTransformer(str(base), device="cuda", model_kwargs={"dtype": torch.float32})
    if any(p.is_floating_point() and p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Base model is not float32")
    model.prompts.update({"query": QUERY_PROMPT, "document": DOCUMENT_PROMPT})
    set_max_length(model, 128)

    def dev_score(current):
        q = current.encode(
            [x["query"] for x in dev],
            prompt=QUERY_PROMPT,
            batch_size=2,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        d = current.encode(
            ["Text\n" + x["positive"] for x in dev],
            prompt=DOCUMENT_PROMPT,
            batch_size=2,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        if not np.isfinite(q).all() or not np.isfinite(d).all():
            raise ValueError("Non-finite embeddings")
        rank = np.argsort(-q @ d.T, axis=1)
        return float(
            np.mean([1 / (int(np.where(rank[i] == i)[0][0]) + 1) for i in range(len(dev))])
        )

    before = dev_score(model)
    data = Dataset.from_dict(
        {
            "anchor": [x["query"] for x in train],
            "positive": ["Text\n" + x["positive"] for x in train],
        }
    )
    with tempfile.TemporaryDirectory() as tmp:
        args = SentenceTransformerTrainingArguments(
            output_dir=tmp,
            num_train_epochs=1,
            max_steps=6,
            per_device_train_batch_size=4,
            learning_rate=2e-5,
            warmup_steps=0,
            seed=13,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            fp16=False,
            bf16=False,
            logging_nan_inf_filter=False,
            dataloader_num_workers=0,
            prompts={"anchor": QUERY_PROMPT, "positive": DOCUMENT_PROMPT},
        )
        trainer = SentenceTransformerTrainer(
            model=model,
            args=args,
            train_dataset=data,
            loss=CachedMultipleNegativesRankingLoss(model, mini_batch_size=2),
        )
        result = trainer.train()
        if result.global_step != 6 or not math.isfinite(result.training_loss):
            raise RuntimeError("Unexpected training steps or non-finite loss")
        after = dev_score(model)
        set_max_length(model, 8192)
        sample = [dev[0]["query"], dev[1]["query"]]
        reference = model.encode(
            sample,
            prompt=QUERY_PROMPT,
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        saved = Path(tmp) / "model"
        model.save_pretrained(str(saved), create_model_card=False)
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        restored = SentenceTransformer(
            str(saved), device="cuda", model_kwargs={"dtype": torch.float32}
        )
        check = restored.encode(
            sample,
            prompt=QUERY_PROMPT,
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        if restored.max_seq_length != 8192 or not np.allclose(reference, check, rtol=0, atol=1e-3):
            raise RuntimeError("Reloaded model failed verification")
        metrics = {
            "status": "experimental_smoke_only",
            "train_pairs": len(train),
            "dev_pairs": len(dev),
            "steps": result.global_step,
            "loss": result.training_loss,
            "dev_mrr_before": before,
            "dev_mrr_after": after,
            "peak_gpu_bytes": torch.cuda.max_memory_reserved(),
            "base_sha256": BASE_SHA256,
        }
        (saved / "smoke_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(saved), str(output))
    return metrics
