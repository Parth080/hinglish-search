"""Generate training queries for training documents with a local LLM.

Held-out documents are what prove the model generalizes, so they must never get
generated queries. ``load_train_docs`` picks only ``split == "train"``, and every
entry point also calls ``require_train``, so a held-out document that arrives by
any other route raises before a single request is sent.

A full run takes hours on a laptop, so it has to survive stopping at any moment.
Each document's rows go to ``data/train/raw/<run>.jsonl`` in one append, and a
restart skips the documents already there. A run file belongs to one model and one
prompt version: resuming with either changed raises instead of mixing them.
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel
from tqdm import tqdm

from hinglish_search.gen.ollama import (
    ChatReply,
    ModelNotPulled,
    OllamaBadOutput,
    OllamaClient,
    OllamaError,
    OllamaUnavailable,
)
from hinglish_search.gen.prompts import (
    PROMPT_VERSION,
    STYLES,
    QueryBatch,
    build_messages,
)
from hinglish_search.paths import DOCS_PATH, TRAIN_DIR
from hinglish_search.schema import Doc, TrainQuery, read_jsonl
from hinglish_search.text import has_devanagari, is_mixed_script, tokenize

RAW_DIR = TRAIN_DIR / "raw"
MAX_QUERY_TOKENS = 40  # longer than anything people type into a search box
DIGEST_CHARS = 12


class HeldOutDocumentError(ValueError):
    """A document outside the training split reached the generator."""


def require_train(docs: Sequence[Doc]) -> None:
    """Raise unless every document is on the training side of the split.

    An unset split also fails: such a document never went through the build step,
    so nothing says it is safe to train on.
    """
    outside = [f"{doc.doc_id} ({doc.split})" for doc in docs if doc.split != "train"]
    if outside:
        raise HeldOutDocumentError(
            f"{len(outside)} documents are not split=train, first few: {outside[:5]}"
        )


def load_train_docs(docs_path: Path = DOCS_PATH) -> list[Doc]:
    """The training documents of the built corpus, in file order."""
    docs = [doc for doc in read_jsonl(docs_path, Doc) if doc.split == "train"]
    if not docs:
        raise ValueError(f"{docs_path} has no split=train documents; build the corpus first")
    return docs


def run_path(run: str, raw_dir: Path = RAW_DIR) -> Path:
    return Path(raw_dir) / f"{run}.jsonl"


def generator_name(model: str, digest: str) -> str:
    """The model's tag plus its weights, because a tag can move to new weights."""
    return f"{model}@{digest.removeprefix('sha256:')[:DIGEST_CHARS]}"


def doc_seed(doc_id: str) -> int:
    """A stable seed per document.

    This does not make runs repeatable: the MLX runner gave different replies for
    the same seed. The raw run file is the record of what was generated, not a rerun.
    """
    return int.from_bytes(hashlib.sha256(doc_id.encode()).digest()[:4], "big")


def _usable(style: str, text: str) -> bool:
    """Reject what the prompt ruled out: wrong script, or nothing like a search query."""
    tokens = tokenize(text)
    if not tokens or len(tokens) > MAX_QUERY_TOKENS:
        return False
    if style == "mixed_script":
        return is_mixed_script(text)
    return not has_devanagari(text)


def batch_to_rows(doc: Doc, batch: BaseModel, generator: str) -> list[TrainQuery]:
    """Turn a model reply into rows, keeping only the usable queries."""
    rows: list[TrainQuery] = []
    for style in STYLES:
        for text in getattr(batch, style.name):
            cleaned = " ".join(text.split())
            if _usable(style.name, cleaned):
                rows.append(
                    TrainQuery(
                        text=cleaned,
                        doc_id=doc.doc_id,
                        style=style.name,
                        generator=generator,
                        prompt_version=PROMPT_VERSION,
                    )
                )
    return rows


def ask_model(
    doc: Doc, client: OllamaClient, model: str, options: dict[str, float | int]
) -> ChatReply:
    """One request for one document. The last gate before text reaches the model."""
    require_train([doc])
    return client.chat(
        model, build_messages(doc), QueryBatch, {**options, "seed": doc_seed(doc.doc_id)}
    )


def _cut_torn_tail(path: Path) -> None:
    """Remove a final write that a crash left unfinished.

    A cut-off line means the last document may be incomplete, so all its rows go and
    the restart regenerates it. If the cut fell on another document's first row, one
    whole document is redone for nothing, which is cheaper than keeping a partial one.
    """
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    lines = data.split(b"\n")[:-1]
    if lines:
        last_doc = json.loads(lines[-1])["doc_id"]
        while lines and json.loads(lines[-1])["doc_id"] == last_doc:
            lines.pop()
    path.write_bytes(b"".join(line + b"\n" for line in lines))


def finished_doc_ids(path: Path, generator: str) -> set[str]:
    """Documents already done in this run file. Refuses another model's or prompt's file."""
    if not path.exists():
        return set()
    _cut_torn_tail(path)
    rows = read_jsonl(path, TrainQuery)
    foreign = {(row.generator, row.prompt_version) for row in rows} - {(generator, PROMPT_VERSION)}
    if foreign:
        raise ValueError(
            f"{path} was written by {sorted(foreign)}, not ({generator}, {PROMPT_VERSION}). "
            "Choose a new run name, so one file never mixes models or prompts."
        )
    return {row.doc_id for row in rows}


def append_rows(path: Path, rows: Sequence[TrainQuery]) -> None:
    """Write one document's rows in a single call and force them to disk."""
    payload = "".join(
        json.dumps(json.loads(row.model_dump_json()), ensure_ascii=False, sort_keys=True) + "\n"
        for row in rows
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


@dataclass(frozen=True)
class RunReport:
    path: str
    documents: int
    skipped: int  # finished in an earlier session
    generated: int
    failed: int  # no usable reply, or nothing usable in it; retried on the next run
    rows: int
    seconds_per_doc: float | None
    failed_doc_ids: tuple[str, ...]


def generate_run(
    docs: Sequence[Doc],
    client: OllamaClient,
    model: str,
    run: str,
    options: dict[str, float | int],
    raw_dir: Path = RAW_DIR,
    limit: int | None = None,
    max_consecutive_failures: int = 5,
) -> RunReport:
    """Generate for every unfinished document, up to ``limit`` of them.

    A bad reply costs one document, not the run, and that document is retried on
    the next start. A long streak of failures stops the run, because hours of
    churn help nobody. A server that goes down stops it at once.
    """
    require_train(docs)
    generator = generator_name(model, client.model_digest(model))
    path = run_path(run, raw_dir)
    finished = finished_doc_ids(path, generator)
    pending = [doc for doc in docs if doc.doc_id not in finished]
    if limit is not None:
        pending = pending[:limit]

    seconds: list[float] = []
    failed: list[str] = []
    streak = 0
    rows_written = 0
    for doc in tqdm(pending, desc=run, unit="doc"):
        try:
            reply = ask_model(doc, client, model, options)
            rows = batch_to_rows(doc, reply.parsed, generator)
        except (OllamaUnavailable, ModelNotPulled):
            raise
        except OllamaError:
            rows = []
        if not rows:
            failed.append(doc.doc_id)
            streak += 1
            if streak >= max_consecutive_failures:
                raise OllamaError(f"{streak} documents failed in a row, last was {doc.doc_id}")
            continue
        streak = 0
        append_rows(path, rows)
        rows_written += len(rows)
        seconds.append(reply.seconds)

    return RunReport(
        path=str(path),
        documents=len(docs),
        skipped=sum(doc.doc_id in finished for doc in docs),
        generated=len(seconds),
        failed=len(failed),
        rows=rows_written,
        seconds_per_doc=statistics.fmean(seconds) if seconds else None,
        failed_doc_ids=tuple(failed),
    )


@dataclass(frozen=True)
class Estimate:
    """Timing from a small batch. This replaces the plan's API cost estimate."""

    model: str
    sample_docs: int
    failed: int
    seconds_per_doc_mean: float
    seconds_per_doc_p90: float
    output_tokens_per_second: float
    usable_queries_per_doc: float
    documents_to_generate: int
    projected_hours: float


def _spread_sample(docs: Sequence[Doc], size: int) -> list[Doc]:
    """A stable sample in hashed order, because file order runs source by source."""
    return sorted(docs, key=lambda doc: hashlib.sha256(doc.doc_id.encode()).digest())[:size]


def estimate_run(
    docs: Sequence[Doc],
    client: OllamaClient,
    model: str,
    options: dict[str, float | int],
    sample_size: int = 5,
) -> Estimate:
    """Time a small batch and project the full run. Writes nothing."""
    require_train(docs)
    generator = generator_name(model, client.model_digest(model))
    replies: list[ChatReply] = []
    usable = 0
    failed = 0
    for doc in tqdm(_spread_sample(docs, sample_size), desc="estimate", unit="doc"):
        try:
            reply = ask_model(doc, client, model, options)
        except OllamaBadOutput:
            failed += 1
            continue
        replies.append(reply)
        usable += len(batch_to_rows(doc, reply.parsed, generator))
    if not replies:
        raise OllamaError(f"{model}: every document in the sample failed")

    seconds = sorted(reply.seconds for reply in replies)
    mean = statistics.fmean(seconds)
    return Estimate(
        model=model,
        sample_docs=len(replies),
        failed=failed,
        seconds_per_doc_mean=mean,
        seconds_per_doc_p90=seconds[min(len(seconds) - 1, int(0.9 * len(seconds)))],
        output_tokens_per_second=sum(reply.output_tokens for reply in replies) / sum(seconds),
        usable_queries_per_doc=usable / len(replies),
        documents_to_generate=len(docs),
        projected_hours=mean * len(docs) / 3600,
    )
