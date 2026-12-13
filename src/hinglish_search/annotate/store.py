"""The files of one test set, and the only code that changes them.

Hours of human work live in these files and nothing can undo a bad write, so three
rules hold everywhere:

* New rows only ever append, which cannot damage earlier rows.
* Any other change replaces the whole file atomically, so a crash leaves the old
  file or the new one and never half of either.
* Every read-then-write holds one lock, shared by the server's threads, the CSV
  import and anyone running a command in a second terminal.

The stage is read from the manifest on every call and never kept in memory, so a
freeze run in another terminal applies to the server's very next request.
"""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from hinglish_search.paths import TESTSET_DIR
from hinglish_search.schema import ModelT, Qrel, Query, read_jsonl, write_jsonl
from hinglish_search.testset import (
    MANIFEST_NAME,
    NO_ANSWER_NAME,
    QRELS_NAME,
    QUERIES_NAME,
    query_text_fingerprint,
)

WRITING = "writing"  # no manifest yet
QUERIES_FROZEN = "queries_frozen"
JUDGMENTS_FROZEN = "judgments_frozen"

POOL_NAME = "pool.jsonl"
POOL_META_NAME = "pool_meta.json"
GRANTS_NAME = "grants.jsonl"
# freeze_judgments rejects two rows for one query and document, so the second
# judge's rows cannot share qrels.jsonl.
SECOND_QRELS_NAME = "qrels_second.jsonl"
# validate_testset rejects judgments for a query it cannot find, so the zeros of a
# no-answer query leave qrels.jsonl with it. They stay here for the second judge
# comparison, and come back if the query is restored.
NO_ANSWER_QRELS_NAME = "no_answer_qrels.jsonl"
LOCK_NAME = ".lock"


class Refused(ValueError):
    """A rule refused this input. The message is written for the person typing."""


class StageError(RuntimeError):
    """The order of work does not allow this yet, or any more."""


class NotFound(LookupError):
    """The thing asked for is not in this test set."""


class Grant(BaseModel):
    """A person's CC BY 4.0 grant over what they write and judge."""

    model_config = ConfigDict(extra="forbid")

    pseudonym: str
    licence: Literal["CC-BY-4.0"] = "CC-BY-4.0"
    granted_on: str  # ISO date
    via: Literal["app", "form", "held"]  # held: the owner has it in writing elsewhere


class PoolRow(BaseModel):
    """One query's documents to judge.

    It has no field for a retriever or a rank, and forbids extras, because a judge
    who can see which system found a document is no longer a blind judge.
    """

    model_config = ConfigDict(extra="forbid")

    query_id: str
    doc_ids: list[str]


def _as_line(row: BaseModel) -> str:
    """One row exactly as ``schema.write_jsonl`` would write it."""
    payload = json.loads(row.model_dump_json(exclude_none=False))
    return json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n"


class Store:
    """One test set folder. Reads are always fresh from disk."""

    def __init__(self, directory: Path = TESTSET_DIR) -> None:
        self.directory = Path(directory)

    def path(self, name: str) -> Path:
        return self.directory / name

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Hold the set's lock. It does not nest, so take it once per operation."""
        self.directory.mkdir(parents=True, exist_ok=True)
        with open(self.path(LOCK_NAME), "w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def read(self, name: str, model: type[ModelT]) -> list[ModelT]:
        path = self.path(name)
        return read_jsonl(path, model) if path.exists() else []

    def append(self, name: str, row: BaseModel) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        with open(self.path(name), "a", encoding="utf-8") as handle:
            handle.write(_as_line(row))
            handle.flush()
            os.fsync(handle.fileno())

    def replace(self, name: str, rows: Iterable[BaseModel]) -> None:
        """Swap a whole file for new rows, all at once."""
        target = self.path(name)
        scratch = target.with_name(target.name + ".tmp")
        write_jsonl(scratch, rows)
        with open(scratch, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(scratch, target)

    def queries(self) -> list[Query]:
        return self.read(QUERIES_NAME, Query)

    def no_answer(self) -> list[Query]:
        return self.read(NO_ANSWER_NAME, Query)

    def written(self) -> list[Query]:
        """Everything people wrote, the same set the freeze fingerprints."""
        return self.queries() + self.no_answer()

    def qrels(self) -> list[Qrel]:
        return self.read(QRELS_NAME, Qrel)

    def second_qrels(self) -> list[Qrel]:
        return self.read(SECOND_QRELS_NAME, Qrel)

    def no_answer_qrels(self) -> list[Qrel]:
        return self.read(NO_ANSWER_QRELS_NAME, Qrel)

    def pool(self) -> dict[str, list[str]]:
        return {row.query_id: row.doc_ids for row in self.read(POOL_NAME, PoolRow)}

    def pool_meta(self) -> dict | None:
        path = self.path(POOL_META_NAME)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def manifest(self) -> dict | None:
        path = self.path(MANIFEST_NAME)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def stage(self) -> str:
        manifest = self.manifest()
        return manifest["stage"] if manifest else WRITING

    def require_writing(self) -> None:
        if self.stage() != WRITING:
            raise StageError("The queries are frozen. Nothing can be added or changed now.")

    def require_frozen_queries(self) -> None:
        """Refuse unless the queries are frozen and are still what was frozen."""
        manifest = self.manifest()
        if manifest is None:
            raise StageError(
                "The queries are not frozen yet. Documents stay hidden until they are."
            )
        if query_text_fingerprint(self.written()) != manifest["query_text_fingerprint"]:
            raise StageError("The queries changed after the freeze. Stop and find out why.")

    def require_judging(self) -> None:
        """Refuse unless documents may be shown and judged right now."""
        self.require_frozen_queries()
        if self.stage() != QUERIES_FROZEN:
            raise StageError("The judgments are frozen. Nothing can be changed now.")
        if not self.path(POOL_NAME).exists():
            raise StageError("The documents are not pooled yet, so there is nothing to judge.")

    def granted(self) -> set[str]:
        return {row.pseudonym for row in self.read(GRANTS_NAME, Grant)}

    def record_grant(self, pseudonym: str, via: Literal["app", "form", "held"]) -> None:
        if pseudonym not in self.granted():
            self.append(
                GRANTS_NAME,
                Grant(pseudonym=pseudonym, granted_on=date.today().isoformat(), via=via),
            )

    def require_grant(self, pseudonym: str) -> None:
        if pseudonym not in self.granted():
            raise Refused(f"{pseudonym} has no CC BY 4.0 grant on record. Sign in first.")
