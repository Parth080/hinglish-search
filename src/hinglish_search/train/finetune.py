"""Fine-tune an embedding model on Hinglish queries and save the best epoch.

The loss counts every other document in a batch as wrong for a query, so a batch
can teach falsehoods. Two queries for one document would push that document away
from its own query. The no-duplicates sampler stops that, and
``answer_safe_sampler`` extends it to answer groups, because a translation has
different text but is still the right answer.

Saving is careful for three reasons:

* A pilot trained at 96 tokens and saved that limit into the model, which would
  have truncated every document at serving. Training length is a setting here.
  The saved limit is always the spec's, so the tuned model is scored and served
  at the same length as the base model it is compared with.
* A model that fails a check must not look finished. Work happens under
  ``runs/<run-name>/``, and ``models/<run-name>/`` appears only after the saved
  files have been reloaded and shown to give the embeddings that were scored.
* ``from_pretrained`` only warns about missing weights, so a bad save would still
  load. Comparing embeddings after the reload catches that.
"""

from __future__ import annotations

import gc
import json
import math
import shutil
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import typer
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.base.sampler import NoDuplicatesBatchSampler
from sentence_transformers.sentence_transformer.evaluation import NanoBEIREvaluator
from sentence_transformers.sentence_transformer.losses import (
    CachedMultipleNegativesRankingLoss,
    MultipleNegativesRankingLoss,
)
from transformers import TrainerCallback

from hinglish_search.eval.querysets import QuerySet
from hinglish_search.eval.retrievers import build_retriever
from hinglish_search.eval.specs import get_spec
from hinglish_search.paths import DOCS_PATH, MODELS, PROXY_DIR, RUNS, TESTSET_DIR
from hinglish_search.schema import Doc, read_jsonl
from hinglish_search.seqlen import set_max_length
from hinglish_search.train.config import (
    TRAIN_CONFIG_PATH,
    Prompts,
    TrainConfig,
    load_train_config,
)
from hinglish_search.train.prepare import ROWS_PATH, TrainRow, check_rows
from hinglish_search.train.regression import check_regression, english_evaluator
from hinglish_search.train.runlog import append_run, run_record
from hinglish_search.train.safety import NanEmbeddingError, check_embeddings, require_float32
from hinglish_search.train.selection import (
    score_model,
    selection_score,
    selection_sets,
    summarize,
)

ANCHOR_COLUMN = "anchor"
POSITIVE_COLUMN = "positive"
RELOAD_TOLERANCE = 1e-3  # the same weights on the same device differ only by rounding


def ranking_loss(model: SentenceTransformer, mini_batch_size: int | None):
    """In-batch negatives loss. With a mini-batch size, GradCache gives the same loss in
    less memory: the first real run ran out of memory at batch 32 and 256 tokens on both
    a 48 GB Mac and a 16 GB T4."""
    if mini_batch_size is None:
        return MultipleNegativesRankingLoss(model)
    return CachedMultipleNegativesRankingLoss(model, mini_batch_size=mini_batch_size)


def pick_device(requested: str = "auto") -> str:
    """CUDA, then MPS, then CPU, unless the config names one."""
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_base_model(spec: Mapping[str, Any], device: str) -> SentenceTransformer:
    """Load a spec's model through the benchmark's own loader.

    That loader is the one place that knows a spec's revision, its text-only
    settings and how geevec-lite is rebuilt, so the model being tuned is exactly
    the baseline it will be compared with.
    """
    if spec["kind"] != "dense":
        raise ValueError(f"{spec['name']} is {spec['kind']}; only dense models can be fine-tuned")
    model = build_retriever(dict(spec))._load_encoder().to(device)
    require_float32(model)
    return model


@contextmanager
def serving_length(model: SentenceTransformer, length: int) -> Iterator[None]:
    """Score and save at the serving length, then go back to training length."""
    training_length = model.max_seq_length
    set_max_length(model, length)
    try:
        yield
    finally:
        set_max_length(model, training_length)


@dataclass(frozen=True)
class EmbeddingSample:
    """Real training text, spread across the rows, embedded to look for NaN."""

    queries: list[str]
    documents: list[str]
    prompts: Prompts
    batch_size: int

    @classmethod
    def from_rows(
        cls, rows: Sequence[TrainRow], size: int, prompts: Prompts, batch_size: int
    ) -> EmbeddingSample:
        chosen = list(rows[:: max(1, len(rows) // size)])[:size]
        return cls(
            [row.anchor for row in chosen], [row.positive for row in chosen], prompts, batch_size
        )

    def _encode(self, model: SentenceTransformer, texts: list[str], prompt: str) -> np.ndarray:
        return model.encode(
            texts,
            prompt=prompt,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def embed(self, model: SentenceTransformer, where: str) -> np.ndarray:
        vectors = np.vstack(
            [
                self._encode(model, self.queries, self.prompts.query),
                self._encode(model, self.documents, self.prompts.document),
            ]
        )
        check_embeddings(vectors, where)
        return vectors


class NanGuard(TrainerCallback):
    """Fails training early, so a run does not spend hours after going bad."""

    def __init__(self, sample: EmbeddingSample, every_steps: int) -> None:
        self._sample = sample
        self._every_steps = every_steps

    def on_step_end(self, args, state, control, model=None, **kwargs) -> None:
        if state.global_step % self._every_steps == 0:
            self._sample.embed(model, f"training step {state.global_step}")


class BestEpoch(TrainerCallback):
    """Scores the model after each epoch and saves it when it is the best so far."""

    def __init__(
        self,
        config: TrainConfig,
        prompts: Prompts,
        query_sets: Sequence[QuerySet],
        sample: EmbeddingSample,
        serve_length: int,
        save_dir: Path,
    ) -> None:
        self._config = config
        self._prompts = prompts
        self._query_sets = query_sets
        self._sample = sample
        self._serve_length = serve_length
        self.save_dir = save_dir
        self.history: list[dict[str, Any]] = []
        self.best_score = -math.inf
        self.best_epoch: float | None = None
        self.reference: np.ndarray | None = None  # embeddings of what was saved
        self.seconds = 0.0  # time spent here, kept out of the training time

    def on_epoch_end(self, args, state, control, model=None, **kwargs) -> None:
        started = time.monotonic()
        with serving_length(model, self._serve_length):
            results = score_model(
                model,
                f"{self._config.run_name}-epoch-{state.epoch:g}",
                self._prompts,
                self._query_sets,
                self._config.encode_batch_size,
            )
            score = selection_score(results, self._config.selection_metric)
            self.history.append(
                {
                    "epoch": state.epoch,
                    "step": state.global_step,
                    "score": score,
                    "sets": summarize(results),
                }
            )
            if score > self.best_score:
                self.best_score = score
                self.best_epoch = state.epoch
                model.save_pretrained(str(self.save_dir), create_model_card=False)
                self.reference = self._sample.embed(model, f"epoch {state.epoch:g}")
        self.seconds += time.monotonic() - started


def to_dataset(rows: Sequence[TrainRow]) -> Dataset:
    """Columns in the order the loss reads them: anchor, positive, then negatives."""
    columns = {
        ANCHOR_COLUMN: [row.anchor for row in rows],
        POSITIVE_COLUMN: [row.positive for row in rows],
    }
    for index in range(len(rows[0].negatives)):
        columns[f"negative_{index + 1}"] = [row.negatives[index] for row in rows]
    return Dataset.from_dict(columns)


def answer_safe_sampler(rows: Sequence[TrainRow]) -> Callable[..., NoDuplicatesBatchSampler]:
    """A no-duplicates sampler that also treats one answer group as a duplicate.

    The library sampler compares exact text, so a Hindi twin would slip past it
    and act as a negative for its English copy. It compares every column it is
    given, so it gets a copy of the data with group ids added. Training still
    reads only the text columns, because the sampler passes on row numbers alone.
    """
    groups = {"positive_group": [row.group_id for row in rows]}
    for index in range(len(rows[0].negative_group_ids)):
        groups[f"negative_group_{index + 1}"] = [row.negative_group_ids[index] for row in rows]

    def build(dataset: Dataset, **kwargs: Any) -> NoDuplicatesBatchSampler:
        for name, values in groups.items():
            dataset = dataset.add_column(name, values)
        return NoDuplicatesBatchSampler(dataset, **kwargs)

    return build


def training_arguments(
    config: TrainConfig,
    output_dir: Path,
    prompts: Prompts,
    dataset: Dataset,
    sampler: Callable[..., NoDuplicatesBatchSampler],
    device: str,
) -> SentenceTransformerTrainingArguments:
    column_prompts = {
        column: prompts.query if column == ANCHOR_COLUMN else prompts.document
        for column in dataset.column_names
    }
    return SentenceTransformerTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.epochs,
        max_steps=config.max_steps or -1,
        per_device_train_batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        warmup_steps=config.warmup_ratio,  # a float below 1 is a share of all steps
        seed=config.seed,
        logging_steps=config.logging_steps,
        # By default a NaN loss is swapped for a running average, which hides it.
        logging_nan_inf_filter=False,
        save_strategy="no",  # BestEpoch does the saving
        report_to=[],
        fp16=False,
        bf16=False,
        use_cpu=device == "cpu",
        dataloader_num_workers=0,
        dataloader_pin_memory=device == "cuda",  # MPS has no pinned memory
        batch_sampler=sampler,
        prompts=column_prompts,
    )


def verify_saved(
    path: Path,
    serve_length: int,
    prompts: Prompts,
    sample: EmbeddingSample,
    reference: np.ndarray,
    device: str,
) -> SentenceTransformer:
    """Reload the saved files and prove they are the model that was scored."""
    # "auto" keeps what the files hold. Forcing float32 here would hide a float16 save.
    model = SentenceTransformer(str(path), device=device, model_kwargs={"dtype": "auto"})
    require_float32(model)

    saved_prompts = Prompts(model.prompts.get("query", ""), model.prompts.get("document", ""))
    if saved_prompts != prompts:
        raise ValueError(f"saved prompts {saved_prompts} differ from the spec's {prompts}")
    if model.max_seq_length != serve_length:
        raise ValueError(
            f"saved length {model.max_seq_length} is not {serve_length}, "
            "so serving would truncate differently from what was scored"
        )
    reloaded = sample.embed(model, "reloaded model")
    if not np.allclose(reloaded, reference, rtol=0.0, atol=RELOAD_TOLERANCE):
        raise ValueError("the reloaded model gives different embeddings from the one scored")
    return model


def _release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _train(
    config: TrainConfig,
    spec: Mapping[str, Any],
    rows: Sequence[TrainRow],
    query_sets: Sequence[QuerySet],
    evaluator: NanoBEIREvaluator,
    work_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Score the base, train, verify what was saved, compare, then publish it to models/."""
    device = pick_device(config.device)
    prompts = Prompts.from_spec(spec)
    batch_size = config.encode_batch_size
    serve_length = spec["max_seq_length"]
    settings = config.nan_check

    model = load_base_model(spec, device)
    model.prompts.update({"query": prompts.query, "document": prompts.document})
    sample = EmbeddingSample.from_rows(rows, settings.sample_size, prompts, batch_size)
    before = score_model(model, f"{config.run_name}-base", prompts, query_sets, batch_size)
    set_max_length(model, config.train_max_seq_length)

    checkpoints = work_dir / "checkpoints"
    selector = BestEpoch(config, prompts, query_sets, sample, serve_length, checkpoints / "best")
    dataset = to_dataset(rows)
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_arguments(
            config, checkpoints, prompts, dataset, answer_safe_sampler(rows), device
        ),
        train_dataset=dataset,
        loss=ranking_loss(model, config.loss_mini_batch_size),
        callbacks=[NanGuard(sample, settings.every_steps), selector],
    )
    started = time.monotonic()
    outcome = trainer.train()
    train_seconds = time.monotonic() - started - selector.seconds

    if not math.isfinite(outcome.training_loss):
        raise NanEmbeddingError(f"training loss is {outcome.training_loss}")
    if selector.reference is None:
        raise RuntimeError("no epoch produced a usable score, so nothing was saved")

    del trainer, model
    _release_memory()
    tuned = verify_saved(
        selector.save_dir, serve_length, prompts, sample, selector.reference, device
    )
    # Publish before the regression check: a check that crashes (it ran out of GPU memory
    # once) must not cost a trained, verified model. `hs train regression` reruns it.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(selector.save_dir), str(output_dir))
    _release_memory()
    try:
        regression = check_regression(
            load_base_model(spec, device),
            tuned,
            prompts,
            query_sets,
            evaluator,
            config.regression.tolerance,
            batch_size,
            config.regression.english_max_length,
        )
    except Exception as error:  # noqa: BLE001 - recorded loudly, never silently dropped
        print(
            f"REGRESSION CHECK FAILED: {error!r}. The model is saved in {output_dir}; "
            "run `hs train regression` in a fresh process to measure it.",
            flush=True,
        )
        regression = {"error": repr(error), "flagged": None, "unmeasured": ["all"]}
    return {
        "device": device,
        "rows": len(rows),
        "selection_sets": [query_set.name for query_set in query_sets],
        "selection_metric": config.selection_metric,
        "base_score": selection_score(before, config.selection_metric),
        "base_sets": summarize(before),
        "epochs": selector.history,
        "best_epoch": selector.best_epoch,
        "best_score": selector.best_score,
        "train_loss": outcome.training_loss,
        "train_seconds": train_seconds,
        "seconds_per_step": train_seconds / outcome.global_step,
        "regression": regression,
    }


def finetune(
    config: TrainConfig,
    rows_path: Path = ROWS_PATH,
    docs_path: Path = DOCS_PATH,
    testset_dir: Path = TESTSET_DIR,
    proxy_dir: Path = PROXY_DIR,
    models_dir: Path = MODELS,
    runs_dir: Path = RUNS,
) -> dict[str, Any]:
    """Train, select on dev, verify, save and log one run. Returns its metrics."""
    output_dir = Path(models_dir) / config.run_name
    if output_dir.exists():
        raise FileExistsError(
            f"{output_dir} exists. Nothing here is versioned, so pick a new name."
        )

    rows = read_jsonl(rows_path, TrainRow)
    if not rows:
        raise ValueError(f"no training rows in {rows_path}")
    check_rows(rows, read_jsonl(docs_path, Doc))
    query_sets = selection_sets(testset_dir, proxy_dir)
    if not query_sets:
        raise ValueError("no dev split and no proxy set, so nothing can select a model")
    spec = get_spec(config.base_model)
    if not spec.get("max_seq_length"):
        raise ValueError(f"{spec['name']} sets no max_seq_length, so serving length is undefined")
    # Built before training, so a failed download cannot waste a finished run.
    evaluator = english_evaluator(
        Prompts.from_spec(spec), config.regression.nanobeir_datasets, config.encode_batch_size
    )

    work_dir = Path(runs_dir) / config.run_name
    settings = config.model_dump()
    try:
        metrics = _train(config, spec, rows, query_sets, evaluator, work_dir, output_dir)
    except Exception as error:
        failed = run_record(config.run_name, settings, rows_path, docs_path, None, repr(error))
        append_run(failed, runs_dir)
        raise
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    append_run(run_record(config.run_name, settings, rows_path, docs_path, metrics), runs_dir)
    return metrics


def recheck_regression(
    config: TrainConfig,
    model_dir: Path,
    testset_dir: Path = TESTSET_DIR,
    proxy_dir: Path = PROXY_DIR,
) -> dict[str, Any]:
    """Compare a saved model with its base again, on today's dev sets.

    Training does this once, but the official dev split may not exist yet then, and the
    Hindi check stays unmeasured until it does.
    """
    spec = get_spec(config.base_model)
    prompts = Prompts.from_spec(spec)
    device = pick_device(config.device)
    return check_regression(
        load_base_model(spec, device),
        SentenceTransformer(str(model_dir), device=device, model_kwargs={"dtype": "auto"}),
        prompts,
        selection_sets(testset_dir, proxy_dir),
        english_evaluator(prompts, config.regression.nanobeir_datasets, config.encode_batch_size),
        config.regression.tolerance,
        config.encode_batch_size,
        config.regression.english_max_length,
    )


app = typer.Typer(add_completion=False)


@app.command()
def main(config: Path = TRAIN_CONFIG_PATH) -> None:
    """Train one run and append it to runs/log.jsonl."""
    print(json.dumps(finetune(load_train_config(config)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    app()
