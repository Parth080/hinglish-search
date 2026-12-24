"""Turn noised rows into the training set, and prove what was removed.

Four removals, in this order:

1. Rows on documents that are no longer ``split=train``. The corpus can be rebuilt
   after a run, so a document that was training data then may be held out now.
2. Repeats and ambiguous rows, with ``hygiene.dedupe_training``.
3. Leaks against all dev, test and proxy query text, with ``hygiene.filter_leaks``.
   The same pass removes rows that echo a worked example from the prompt.
4. Rows over the opening cap. When more than ``limits.max_opening_share`` of the set
   starts with the same two words, rows with that opening are dropped at random
   (fixed seed) until it is under the limit. The corpus has many pages on one topic,
   Income Tax e-filing, so without this the set fails the realism check's opening
   limit. The cap uses the same two-word opening as the check. Sets under
   ``MIN_ROWS_FOR_CAP`` are left alone: in a small set every opening is a large share,
   and the cap would delete it all.

Two states raise instead of carrying on, because either would yield a file that
looks clean and is not. ``find_leaks`` returns nothing for empty input, so missing
query sets would pass as "no leaks". And the query sets are the only proof that the
prompt's examples are not real benchmark queries, since they did not exist when the
prompt was written.
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from hinglish_search.gen.checks import OPENING_TOKENS
from hinglish_search.gen.config import CONFIG_PATH, load_config
from hinglish_search.gen.prompts import EXAMPLE_QUERIES
from hinglish_search.hygiene import dedupe_training, filter_leaks, find_leaks
from hinglish_search.paths import DOCS_PATH, PROXY_DIR, TESTSET_DIR, TRAIN_DIR
from hinglish_search.schema import Doc, Query, TrainQuery, read_jsonl, write_jsonl
from hinglish_search.testset import NO_ANSWER_NAME, QUERIES_NAME
from hinglish_search.text import tokenize

CLEAN_PATH = TRAIN_DIR / "clean.jsonl"
QA_PATH = TRAIN_DIR / "qa_sample.csv"
REPORT_PATH = TRAIN_DIR / "clean_report.json"

QA_ROWS = 100
QA_SEED = 13
QA_EXCERPT_CHARS = 300
OPENING_SEED = 17
MIN_ROWS_FOR_CAP = 1000
QA_COLUMNS = (
    "text",
    "style",
    "doc_id",
    "doc_title",
    "doc_excerpt",
    "sounds_real_y_n",
    "doc_answers_it_y_n",
    "notes",
)
EXAMPLE_SET = "prompt_example"


@dataclass(frozen=True)
class CleanReport:
    rows_in: int
    not_train: int
    repeats: int
    ambiguous: int
    leaks_by_reason: dict[str, int]
    leaks_by_set: dict[str, int]
    rows_out: int
    over_opening_cap: int = 0


def _query_texts(paths: Sequence[Path]) -> list[str]:
    return [query.text for path in paths for query in read_jsonl(path, Query)]


def load_protected_texts(
    testset_dir: Path = TESTSET_DIR, proxy_dir: Path = PROXY_DIR, *, public_benchmarks: bool = False
) -> dict[str, list[str]]:
    """All query text that training must stay away from, by set.

    Uses every written query whatever its split, including no-answer queries, so
    this works both before and after the set is frozen and split.
    """
    testset_dir = Path(testset_dir)
    benchmark = [testset_dir / QUERIES_NAME, testset_dir / NO_ANSWER_NAME]
    protected = {
        "testset": _query_texts([path for path in benchmark if path.exists()]),
        "proxy": _query_texts(sorted(Path(proxy_dir).rglob(QUERIES_NAME))),
    }
    if public_benchmarks:
        # Require both complete public evaluation sets. Synthetic probes cannot replace either.
        for name, size in (("bharat", 100), ("hinglish", 5439)):
            folder = Path(proxy_dir) / "external" / name
            for path in folder.glob("*/queries.jsonl"):
                rows = read_jsonl(path, Query)
                if (
                    len(rows) == size
                    and len({q.query_id for q in rows}) == size
                    and all(q.provenance == "external" and q.split == "test" for q in rows)
                ):
                    break
            else:
                raise ValueError(f"Missing complete public benchmark query registry for {name}")
    empty = [
        name
        for name, texts in protected.items()
        if not texts and not (public_benchmarks and name == "testset")
    ]
    if empty:
        raise ValueError(
            f"no query text found for {empty}. The leak filter would pass everything, "
            "so these sets must exist before the training data is cleaned."
        )
    # Continue protecting any existing human questions in both modes.
    extra = [testset_dir / "multidomain" / name for name in (QUERIES_NAME, NO_ANSWER_NAME)]
    protected["testset"].extend(_query_texts([path for path in extra if path.exists()]))
    return protected


def check_prompt_example(protected: Mapping[str, Sequence[str]]) -> None:
    """Raise if the prompt showed the LLM anything close to a benchmark query."""
    texts = [text for values in protected.values() for text in values]
    leaks = find_leaks(EXAMPLE_QUERIES, texts)
    if leaks:
        example = EXAMPLE_QUERIES[leaks[0].train_index]
        raise ValueError(
            f"{len(leaks)} prompt examples match benchmark queries, such as {example!r}. "
            "The generation run is contaminated: change the prompt and regenerate."
        )


def opening(text: str) -> str:
    """The first words of a query, as the realism check counts them."""
    return " ".join(tokenize(text)[:OPENING_TOKENS])


def cap_openings(
    rows: Sequence[TrainQuery], max_share: float | None, seed: int = OPENING_SEED
) -> tuple[list[TrainQuery], int]:
    """Drop rows at random from any opening above ``max_share`` of the rows.

    Returns the kept rows in their order and how many were dropped.
    """
    if max_share is None or len(rows) < MIN_ROWS_FOR_CAP:
        return list(rows), 0
    keys = [opening(item.text) for item in rows]
    dropped: set[int] = set()
    rng = random.Random(seed)
    while True:
        size = len(rows) - len(dropped)
        counts = Counter(key for index, key in enumerate(keys) if index not in dropped)
        key, count = counts.most_common(1)[0]
        if count <= max_share * size:
            break
        # Dropping x rows of this opening leaves (count - x) / (size - x) <= max_share.
        excess = max(1, math.ceil((count - max_share * size) / (1 - max_share)))
        members = [index for index, item in enumerate(keys) if item == key and index not in dropped]
        dropped.update(rng.sample(members, min(excess, len(members))))
    return [item for index, item in enumerate(rows) if index not in dropped], len(dropped)


def clean_rows(
    rows: Sequence[TrainQuery],
    docs: Sequence[Doc],
    protected: Mapping[str, Sequence[str]],
    max_opening_share: float | None = None,
) -> tuple[list[TrainQuery], CleanReport]:
    """Apply every removal. Pure, so each one can be tested alone."""
    check_prompt_example(protected)
    train_ids = {doc.doc_id for doc in docs if doc.split == "train"}
    doc_groups = {doc.doc_id: doc.group_id or doc.doc_id for doc in docs}

    on_train = [row for row in rows if row.doc_id in train_ids]
    deduped, counts = dedupe_training(on_train, doc_groups)

    sets = {**protected, EXAMPLE_SET: EXAMPLE_QUERIES}
    texts = [text for values in sets.values() for text in values]
    set_names = [name for name, values in sets.items() for _ in values]
    unleaked, leaks = filter_leaks(deduped, texts)
    kept, over_cap = cap_openings(unleaked, max_opening_share)

    return kept, CleanReport(
        rows_in=len(rows),
        not_train=len(rows) - len(on_train),
        repeats=counts["repeats"],
        ambiguous=counts["ambiguous"],
        leaks_by_reason=dict(sorted(Counter(leak.reason for leak in leaks).items())),
        leaks_by_set=dict(sorted(Counter(set_names[leak.test_index] for leak in leaks).items())),
        rows_out=len(kept),
        over_opening_cap=over_cap,
    )


def write_qa_sample(rows: Sequence[TrainQuery], docs: Sequence[Doc], path: Path = QA_PATH) -> int:
    """Write random rows for a person to check by hand. Returns the row count.

    The BOM lets spreadsheet apps read Devanagari correctly. The two y/n columns stay
    empty for the checker.
    """
    by_id = {doc.doc_id: doc for doc in docs}
    chosen = random.Random(QA_SEED).sample(list(rows), min(QA_ROWS, len(rows)))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=QA_COLUMNS, restval="")
        writer.writeheader()
        for row in chosen:
            doc = by_id[row.doc_id]
            writer.writerow(
                {
                    "text": row.text,
                    "style": row.style,
                    "doc_id": row.doc_id,
                    "doc_title": doc.title,
                    "doc_excerpt": doc.text[:QA_EXCERPT_CHARS],
                }
            )
    return len(chosen)


def clean_run(
    input_path: Path,
    docs_path: Path = DOCS_PATH,
    testset_dir: Path = TESTSET_DIR,
    proxy_dir: Path = PROXY_DIR,
    output_path: Path = CLEAN_PATH,
    qa_path: Path = QA_PATH,
    report_path: Path = REPORT_PATH,
    config_path: Path = CONFIG_PATH,
    public_benchmarks: bool = False,
) -> CleanReport:
    """Clean one run's noised rows and write the training set and the QA sample."""
    protected = load_protected_texts(testset_dir, proxy_dir, public_benchmarks=public_benchmarks)
    docs = read_jsonl(docs_path, Doc)
    rows = read_jsonl(input_path, TrainQuery)
    max_share = load_config(config_path).limits.max_opening_share
    kept, report = clean_rows(rows, docs, protected, max_share)
    write_jsonl(output_path, kept)
    write_qa_sample(kept, docs, qa_path)
    Path(report_path).write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")
    return report


def describe(report: CleanReport) -> str:
    """What was removed, in words a person can read after a run."""
    return "\n".join(
        [
            f"rows in:            {report.rows_in}",
            f"not split=train:    {report.not_train}",
            f"repeats:            {report.repeats}",
            f"ambiguous:          {report.ambiguous}",
            f"leaks by reason:    {report.leaks_by_reason}",
            f"leaks by set:       {report.leaks_by_set}",
            f"over opening cap:   {report.over_opening_cap}",
            f"rows out:           {report.rows_out}",
        ]
    )
