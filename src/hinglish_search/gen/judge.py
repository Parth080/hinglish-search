"""A second local model checks that each generated query is answered by its document.

The generator can write a query its document does not answer, or one that makes no
sense. The realism checks cannot see that, so a judge from another model family reads
the document and grades every query: yes, partly or no. ``filter`` keeps a row only
when every named judge said yes.

A judge is an AI, so its verdicts are an AI check, not a human one. Its error rate is
measured with controls: queries shown with a document that did not produce them. A
judge that says yes to many controls is not filtering anything. Controls pair
documents from the same source, so some of them may truly answer each other, and the
control rate is an upper bound on false yeses.

Every verdict records the judge's model and digest, like generated rows do.

Run it with ``python -m hinglish_search.gen.judge --help``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from hinglish_search.gen.generate import generator_name
from hinglish_search.gen.prompts import MAX_DOC_CHARS
from hinglish_search.paths import DOCS_PATH
from hinglish_search.schema import Doc, TrainQuery, doc_to_text, read_jsonl, write_jsonl

JUDGE_PROMPT_VERSION = "j1"
VERDICTS = ("yes", "partly", "no")
MAX_REPLY_TRIES = 3

OPTIONS: dict[str, float | int] = {
    "temperature": 0,
    "seed": 11,
    "num_ctx": 6144,
    "num_predict": 600,
}

SYSTEM_PROMPT = (
    "You check search queries for a search engine used by people in India. "
    "You decide whether a document answers each query. You are strict and literal."
)

USER_PROMPT = """Document:
<<<
{document}
>>>

Search queries. They are in Hinglish: Hindi written in English letters, often mixed with English words and sometimes a Hindi-script word. Informal spelling and typos are normal.
{queries}

For every query, decide:
- "yes": someone who typed this query would find the answer, or the main help they need, in this document.
- "partly": the document is on the same topic and helps a little, but does not answer what the query asks.
- "no": the document does not answer it, or the query does not make sense.

Informal spelling, typos and mixing Hindi with English are never a reason for "no". Judge the meaning only.

Reply as JSON with one entry for every query, in order:
{{"verdicts": [{{"n": 1, "verdict": "yes"}}, {{"n": 2, "verdict": "no"}}]}}"""


class Verdict(BaseModel):
    n: int = Field(ge=1)
    verdict: Literal["yes", "partly", "no"]


class JudgeReply(BaseModel):
    verdicts: list[Verdict]


class Judgment(BaseModel):
    doc_id: str  # the document shown to the judge
    query_doc_id: str  # the document the query was written for
    text: str
    generator: str
    judge: str
    judge_prompt_version: str
    control: bool
    verdict: Literal["yes", "partly", "no"]


def build_messages(doc: Doc, texts: Sequence[str]) -> list[dict[str, str]]:
    """The judge sees the same opening of the document that the generator saw."""
    queries = "\n".join(f"{number}. {text}" for number, text in enumerate(texts, 1))
    user = USER_PROMPT.format(document=doc_to_text(doc)[:MAX_DOC_CHARS], queries=queries)
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def verdicts_in_order(reply: JudgeReply, count: int) -> list[str]:
    """One verdict per query, by number. Raise if any is missing or repeated."""
    by_number: dict[int, str] = {}
    for item in reply.verdicts:
        if item.n in by_number:
            raise ValueError(f"query {item.n} judged twice")
        by_number[item.n] = item.verdict
    missing = [number for number in range(1, count + 1) if number not in by_number]
    extra = sorted(set(by_number) - set(range(1, count + 1)))
    if missing or extra:
        raise ValueError(f"verdicts do not match the queries: missing {missing}, extra {extra}")
    return [by_number[number] for number in range(1, count + 1)]


def judge_texts(client, model: str, doc: Doc, texts: Sequence[str]) -> list[str]:
    """Ask the judge about every text against one document."""
    options = dict(OPTIONS)
    problem = ""
    for attempt in range(MAX_REPLY_TRIES):
        options["seed"] = int(OPTIONS["seed"]) + attempt
        reply = client.chat(model, build_messages(doc, texts), JudgeReply, options)
        try:
            return verdicts_in_order(reply.parsed, len(texts))
        except ValueError as error:
            problem = str(error)
    raise ValueError(f"{model} on {doc.doc_id}: {problem}")


def control_partner(doc_ids: Sequence[str], docs: Mapping[str, Doc]) -> dict[str, str]:
    """Pair each document with another from the same source, deterministically.

    The partner's queries are shown with this document. Same-source pairs are hard
    controls: a tax question shown with another tax page.
    """
    by_source: dict[str, list[str]] = defaultdict(list)
    for doc_id in sorted(doc_ids):
        by_source[docs[doc_id].source_id].append(doc_id)
    everyone = sorted(doc_ids)
    partner: dict[str, str] = {}
    for members in by_source.values():
        pool = members if len(members) > 1 else everyone
        for index, doc_id in enumerate(pool):
            if doc_id in members:
                partner[doc_id] = pool[(index + 1) % len(pool)]
    return {doc_id: other for doc_id, other in partner.items() if other != doc_id}


def drop_partial(path: Path, judge: str, expected: Mapping[tuple[str, bool], int]) -> int:
    """Remove this judge's lines for any job that was cut off mid-write, and broken lines.

    A run killed while writing a document can leave some of its verdicts on disk.
    Resuming would then count that document as done. Dropping its lines makes the next
    run judge it again. Returns the number of lines removed.
    """
    if not path.exists():
        return 0
    lines = path.read_text(encoding="utf-8").splitlines()
    parsed: list[Judgment | None] = []
    for line in lines:
        try:
            parsed.append(Judgment.model_validate_json(line))
        except ValueError:
            parsed.append(None)
    counts = Counter((j.doc_id, j.control) for j in parsed if j is not None and j.judge == judge)
    partial = {key for key, n in counts.items() if n != expected.get(key, n)}
    keep = [
        line
        for line, j in zip(lines, parsed)
        if j is not None and not (j.judge == judge and (j.doc_id, j.control) in partial)
    ]
    dropped = len(lines) - len(keep)
    if dropped:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text("".join(line + "\n" for line in keep), encoding="utf-8")
        temporary.replace(path)
    return dropped


def done_keys(path: Path, judge: str) -> set[tuple[str, bool]]:
    """(document, control) pairs this judge has already finished, for resuming."""
    if not path.exists():
        return set()
    return {(row.doc_id, row.control) for row in read_jsonl(path, Judgment) if row.judge == judge}


def judge_run(
    rows: Sequence[TrainQuery],
    docs: Mapping[str, Doc],
    client,
    model: str,
    out_path: Path,
    controls: bool = False,
    limit: int | None = None,
) -> Counter:
    """Judge every document's queries, plus controls if asked. Safe to stop and restart."""
    judge = generator_name(model, client.model_digest(model))
    by_doc: dict[str, list[TrainQuery]] = defaultdict(list)
    for row in rows:
        by_doc[row.doc_id].append(row)

    jobs: list[tuple[str, str, bool]] = [(doc_id, doc_id, False) for doc_id in sorted(by_doc)]
    if controls:
        partner = control_partner(list(by_doc), docs)
        jobs += [(doc_id, partner[doc_id], True) for doc_id in sorted(partner)]

    expected = {(shown, control): len(by_doc[source]) for shown, source, control in jobs}
    dropped = drop_partial(out_path, judge, expected)
    if dropped:
        print(
            f"removed {dropped} lines from pages cut off mid-write; judging them again", flush=True
        )
    finished = done_keys(out_path, judge)
    pending = [job for job in jobs if (job[0], job[2]) not in finished]
    if limit is not None:
        pending = pending[:limit]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    with out_path.open("a", encoding="utf-8") as handle:
        for shown_id, source_id, control in pending:
            queries = by_doc[source_id]
            texts = [row.text for row in queries]
            verdicts = judge_texts(client, model, docs[shown_id], texts)
            for row, verdict in zip(queries, verdicts):
                judgment = Judgment(
                    doc_id=shown_id,
                    query_doc_id=source_id,
                    text=row.text,
                    generator=row.generator,
                    judge=judge,
                    judge_prompt_version=JUDGE_PROMPT_VERSION,
                    control=control,
                    verdict=verdict,
                )
                handle.write(judgment.model_dump_json() + "\n")
                counts[("control" if control else "real", verdict)] += 1
            handle.flush()
            print(
                f"{judge.split('@')[0]}: {'control' if control else 'real'} {shown_id}"
                f" {Counter(verdicts)}",
                flush=True,
            )
    return counts


def summarize(judgments: Iterable[Judgment]) -> dict[str, dict]:
    """Verdict shares per judge, for real pairs and for controls."""
    tally: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for item in judgments:
        tally[item.judge]["control" if item.control else "real"][item.verdict] += 1
    report: dict[str, dict] = {}
    for judge, kinds in tally.items():
        report[judge] = {}
        for kind, counts in kinds.items():
            total = sum(counts.values())
            report[judge][kind] = {
                "n": total,
                **{verdict: round(counts[verdict] / total, 3) for verdict in VERDICTS},
            }
    return report


def filter_rows(
    rows: Sequence[TrainQuery], judgments: Iterable[Judgment], keep: Sequence[str] = ("yes",)
) -> tuple[list[TrainQuery], Counter]:
    """Keep a row only if every judge that saw it gave a kept verdict, and one did."""
    seen: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    judges: set[str] = set()
    for item in judgments:
        if not item.control:
            seen[(item.doc_id, item.text)][item.judge] = item.verdict
            judges.add(item.judge)
    kept: list[TrainQuery] = []
    reasons: Counter = Counter()
    for row in rows:
        verdicts = seen.get((row.doc_id, row.text), {})
        if set(verdicts) != judges:
            reasons["not judged by every judge"] += 1
        elif all(verdict in keep for verdict in verdicts.values()):
            kept.append(row)
            reasons["kept"] += 1
        else:
            reasons["rejected"] += 1
    return kept, reasons


def main(argv: Sequence[str] | None = None) -> None:
    from hinglish_search.gen.ollama import OllamaClient

    parser = argparse.ArgumentParser(prog="python -m hinglish_search.gen.judge")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Judge a rows file with one local model.")
    run.add_argument("--rows", type=Path, required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--docs", type=Path, default=DOCS_PATH)
    run.add_argument("--controls", action="store_true")
    run.add_argument("--limit", type=int)

    report = commands.add_parser("summary", help="Verdict shares per judge.")
    report.add_argument("verdicts", type=Path, nargs="+")

    keep = commands.add_parser("filter", help="Write the rows every judge said yes to.")
    keep.add_argument("--rows", type=Path, required=True)
    keep.add_argument("--verdicts", type=Path, nargs="+", required=True)
    keep.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "run":
        docs = {doc.doc_id: doc for doc in read_jsonl(args.docs, Doc)}
        rows = read_jsonl(args.rows, TrainQuery)
        with OllamaClient(timeout_seconds=600) as client:
            counts = judge_run(rows, docs, client, args.model, args.out, args.controls, args.limit)
        print(json.dumps({f"{kind}/{verdict}": n for (kind, verdict), n in counts.items()}))
    elif args.command == "summary":
        judgments = [row for path in args.verdicts for row in read_jsonl(path, Judgment)]
        print(json.dumps(summarize(judgments), indent=2))
    else:
        judgments = [row for path in args.verdicts for row in read_jsonl(path, Judgment)]
        kept, reasons = filter_rows(read_jsonl(args.rows, TrainQuery), judgments)
        write_jsonl(args.out, kept)
        print(json.dumps(dict(reasons)))


if __name__ == "__main__":
    main()
