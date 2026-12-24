"""Shared data contract. Every module reads and writes these shapes.

Four ideas here protect the benchmark from fooling itself:

* ``Doc.split`` decides which documents training may touch. ``heldout`` and
  ``heldout_source`` documents never get generated queries. The split is decided
  per group of linked pages, because documents from one page teach each other.
* ``Doc.group_id`` joins near-duplicates and translations. They count as one
  answer in scoring and are never used as negatives for each other.
* ``Doc.url`` is the unit of "page". A source with many topics in one file gives
  each topic its own url, for example with a ``#message-7`` fragment.
* ``Query.provenance`` records who wrote a query. Only frozen, human-written
  sets can produce a result that may be published (see ``testset.py``).
* ``doc_to_text`` is the single way a document becomes text, so every model
  indexes, trains and serves on identical input.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

Language = Literal["en", "hi"]
DocSplit = Literal["train", "heldout", "heldout_source"]
QuerySplit = Literal["dev", "test"]

# human:          typed by a person from their own need. The only kind that can
#                 enter the official benchmark.
# human-parallel: a person wrote it for another purpose (e.g. a translation
#                 corpus). Independent of our generator, but a proxy task.
# llm-pilot:      written by an LLM to smoke-test the pipeline. Never publishable.
# external: evaluation data whose authorship we cannot independently certify.
Provenance = Literal["human", "human-parallel", "llm-pilot", "external"]

QUERY_TAGS: tuple[str, ...] = (
    "roman_hindi",  # Hindi in English letters: "mera paisa kab aayega"
    "code_mixed",  # Hindi and English mixed: "refund status kaise check karein"
    "spelling_variant",  # non-standard Roman spelling: "kese", "kaisey"
    "typo",  # slips: "refnd", "acount"
    "mixed_script",  # Latin and Devanagari in one query: "mera आधार update"
    "casual",  # conversational: "yaar pan card kho gaya ab kya karu"
    "short",  # 3 tokens or fewer
    "long",  # 10 tokens or more
    "english",  # plain English control, for the regression check
)


class Doc(BaseModel):
    """One searchable document, usually a single FAQ question and answer."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    source_id: str
    domain: str
    lang: Language
    title: str
    text: str
    url: str
    # Set by a source adapter when a document has a translation: both versions
    # carry the same key, and the build step puts them in one answer group.
    pair_key: str | None = None
    adapted: bool = False  # True if the text was changed, e.g. to scrub personal data
    retrieved_on: str | None = None  # ISO date of the snapshot; answers can go stale
    group_id: str | None = None  # None until the build step assigns it
    split: DocSplit | None = None  # None until the build step assigns it

    @field_validator("doc_id", "source_id", "domain", "title", "text", "url")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class Source(BaseModel):
    """Where a group of documents came from, and why we may republish them."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    name: str
    publisher: str
    domain: str
    url: str
    languages: list[Language]
    license_class: Literal["explicit-open-licence", "reproduce-with-attribution"]
    license_url: str
    license_quote: str
    attribution: str
    retrieved_on: str  # ISO date


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_id: str
    text: str
    tags: list[str] = Field(default_factory=list)
    domain: str | None = None
    situation: str | None = None  # the prompt the writer saw; None for their own need
    provenance: Provenance
    author: str | None = None  # a pseudonym, never a real name
    split: QuerySplit | None = None

    @field_validator("text")
    @classmethod
    def _text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query text must not be blank")
        return value

    @field_validator("tags")
    @classmethod
    def _known_tags(cls, value: list[str]) -> list[str]:
        unknown = sorted(set(value) - set(QUERY_TAGS))
        if unknown:
            raise ValueError(f"unknown query tags: {unknown}")
        return value


class Qrel(BaseModel):
    """A judgment. 2 answers the query, 1 partly helps, 0 was checked and does not.

    Zero matters. It separates "judged wrong" from "nobody looked", which is how
    the benchmark reports how much of a model's top 10 went unjudged.
    """

    model_config = ConfigDict(extra="forbid")

    query_id: str
    doc_id: str
    relevance: Literal[0, 1, 2] = 2
    judge: str | None = None  # a pseudonym, never a real name


class TrainQuery(BaseModel):
    """A generated training query for one training document."""

    model_config = ConfigDict(extra="forbid")

    text: str
    doc_id: str
    style: str
    generator: str  # e.g. "claude-opus-5-5"
    prompt_version: str


def doc_to_text(doc: Doc) -> str:
    """The one way a document becomes text. Used to index, train and serve."""
    return f"{doc.title.strip()}\n{doc.text.strip()}"


ModelT = TypeVar("ModelT", bound=BaseModel)


def read_jsonl(path: str | Path, model: type[ModelT]) -> list[ModelT]:
    """Read and validate a JSONL file. Errors name the file and line."""
    rows: list[ModelT] = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(model.model_validate_json(line))
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    return rows


def write_jsonl(path: str | Path, rows: Iterable[BaseModel]) -> int:
    """Write rows as JSONL, keeping non-ASCII text readable. Returns row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            payload = json.loads(row.model_dump_json(exclude_none=False))
            handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count
