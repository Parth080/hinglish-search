"""Compare local query generators on small, checked synthetic batches.

Run with ``python -m hinglish_search.gen.pilot --pull-missing``. Nothing reads or
writes the human benchmark. Passing the automatic checks does not establish
naturalness or relevance; review.csv is for that separate human assessment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from hinglish_search.gen.ollama import ModelNotPulled, OllamaClient, OllamaError
from hinglish_search.paths import ROOT
from hinglish_search.text import normalize, tokenize

LOCAL_URL = "http://127.0.0.1:11434"
VERSION = "situation-pilot-v2"
MODELS = {
    "qwen35": "qwen3.5:9b",
    "sarvam-m": "hf.co/sarvamai/sarvam-m-q8-gguf:Q8_0",
    "sarvam30": "hf.co/sarvamai/sarvam-30b-gguf:Q4_K_M",
    "qwen38": "qwen3.8:27b",
    "gemma4": "gemma4:26b",
}
STYLES = ("keywords", "roman_hindi", "code_mixed", "long", "mixed_script")
LIMITS = ((2, 3), (4, 7), (4, 7), (10, 14), (4, 7))
OPTIONS = {"temperature": 0.7, "presence_penalty": 0, "num_ctx": 8192, "num_predict": 2048}
DEVA = re.compile(r"[\u0900-\u097f]")
FORMAL = {"kripya", "mahoday", "avashyak", "prapt", "uplabdh"}

PROMPT = """Generate FIVE synthetic Hinglish search queries for this ONE situation:
Situation {number}: {situation}

Imagine five DIFFERENT needs within this situation. Describe a different fictional
person and need for each. Use descriptions such as their circumstances, not personal
names. These are synthetic pilot examples, not real user submissions.

Return a JSON object with a samples array, containing these five styles IN ORDER:
1. keywords: 2-3 words, a short keyword search
2. roman_hindi: 4-7 words, mostly spoken Hindi in Roman letters
3. code_mixed: 4-7 words, spoken Hindi mixed with everyday English
4. long: 10-14 words, conversationally describing what happened
5. mixed_script: 4-7 words, EXACTLY ONE standalone word in Devanagari;
   every other word must use Roman letters

Count whitespace-separated words. Each sample has situation (the integer {number}),
style (the label above), person (a short English description), and query.
Each query must express its person's need. Do not just reword the same question.
Use natural, everyday wording, varied openings, occasional chat shortcuts and only
occasional plausible typos. Usually omit punctuation. Do not overuse bhai or yaar.
Except for the one Devanagari word, use ordinary a-z letters, not scholarly accents.
Never use kripya, mahoday, avashyak, prapt, or uplabdh.
No personal names, contact details, account numbers or identity numbers.
Do not invent policy facts, deadlines or eligibility rules. Write queries, not answers.
Return JSON only, without Markdown or explanations.
"""


class Sample(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    situation: int = Field(ge=1, le=10)
    style: Literal["keywords", "roman_hindi", "code_mixed", "long", "mixed_script"]
    person: str = Field(min_length=1)
    query: str = Field(min_length=1)


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    samples: list[Sample] = Field(min_length=5, max_length=5)


def query_key(text: str) -> str:
    return " ".join(tokenize(text))


def load_situations(path: Path) -> tuple[str, dict[int, str]]:
    text = path.read_text(encoding="utf-8")
    if "Situations:" not in text:
        raise ValueError("The source prompt needs a 'Situations:' section.")
    section = text.split("Situations:", 1)[1].split("Output requirements:", 1)[0]
    rows = re.findall(r"^([0-9]+)\.\s+(.+)$", section, flags=re.MULTILINE)
    situations = {int(number): line.strip() for number, line in rows}
    if len(rows) != 10 or set(situations) != set(range(1, 11)):
        raise ValueError("The prompt must contain ten numbered situations under 'Situations:'.")
    return text, situations


def check_batch(batch: Batch, number: int, seen: set[str]) -> list[str]:
    problems: list[str] = []
    descriptions: set[str] = set()
    keys = set(seen)
    for index, sample in enumerate(batch.samples):
        label = STYLES[index]
        low, high = LIMITS[index]
        words = sample.query.split()
        if sample.situation != number or sample.style != label:
            problems.append(f"Item {index + 1} must have situation={number}, style={label}.")
        if not low <= len(words) <= high:
            problems.append(f"{label}: use {low}-{high} words; got {len(words)}.")
        deva_words = [word for word in words if DEVA.search(word)]
        expected = 1 if label == "mixed_script" else 0
        if len(deva_words) != expected:
            problems.append(f"{label}: use exactly {expected} Devanagari words.")
        if any(re.search(r"[A-Za-z]", word) for word in deva_words):
            problems.append(f"{label}: the Devanagari word must be standalone.")
        if any(
            char.isalpha() and not char.isascii() and not DEVA.match(char) for char in sample.query
        ):
            problems.append(f"{label}: use ordinary Roman letters, without accents.")
        key = query_key(sample.query)
        if key in keys:
            problems.append(f"{label}: duplicate query; invent a distinct need.")
        keys.add(key)
        person = normalize(sample.person)
        if person in descriptions:
            problems.append(f"{label}: repeated person description; use a distinct need.")
        descriptions.add(person)
        if set(tokenize(sample.query)) & FORMAL:
            problems.append(f"{label}: replace formal Hindi with everyday wording.")
        if re.search(r"\d{6,}|\S+@\S+", sample.query):
            problems.append(f"{label}: remove contact or identity details.")
    return problems


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path, default: object) -> object:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def ollama_command(*arguments: str) -> None:
    # CLI downloads and unloads use the same loopback server as inference.
    command = ["ollama", *arguments]
    print(f"Running {' '.join(command)}; downloads may take several minutes...", flush=True)
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "OLLAMA_HOST": LOCAL_URL},
    )
    if result.returncode:
        transcript = (result.stdout or "") + "\n" + (result.stderr or "")
        transcript = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", transcript)
        detail = "\n".join(transcript.splitlines()[-30:])[-6000:].strip()
        raise OllamaError(
            f"{' '.join(command)} failed (exit status {result.returncode}):\n"
            + (detail or "Ollama returned no error details.")
        )


def run_model(
    client: OllamaClient,
    alias: str,
    source: str,
    situations: dict[int, str],
    output: Path,
    attempts: int,
    pull_missing: bool,
) -> None:
    model = MODELS[alias]
    try:
        digest = client.model_digest(model)
    except ModelNotPulled:
        if not pull_missing:
            raise
        ollama_command("pull", model)
        digest = client.model_digest(model)  # Refuses cloud-backed entries before inference.
    folder = output / alias
    settings = {
        "version": VERSION,
        "model": model,
        "digest": digest,
        "source_prompt": source,
        "batch_prompt": PROMPT,
        "options": OPTIONS,
        "schema": Batch.model_json_schema(),
        "seed": 13,
    }
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    previous = read_json(folder / "metadata.json", {})
    if previous and previous.get("fingerprint") != fingerprint:
        raise ValueError(f"{folder}: model or prompt changed; choose a new --output directory.")
    if not previous and (folder / "samples.json").exists():
        raise ValueError(f"{folder}: samples have no provenance metadata; choose a new directory.")
    write_json(
        folder / "metadata.json",
        {
            **settings,
            "fingerprint": fingerprint,
            "provenance": "llm-pilot",
            "created_at": previous.get("created_at") or datetime.now(UTC).isoformat(),
        },
    )
    accepted = [Sample.model_validate(row) for row in read_json(folder / "samples.json", [])]
    history = read_json(folder / "attempts.json", [])
    seen: set[str] = set()
    finished: set[int] = set()
    for number in sorted({row.situation for row in accepted}):
        batch = Batch(samples=[row for row in accepted if row.situation == number])
        if problems := check_batch(batch, number, seen):
            raise ValueError(f"Saved batch {number} is invalid: {problems}")
        finished.add(number)
        seen.update(query_key(row.query) for row in batch.samples)
    try:
        for number, situation in situations.items():
            if number in finished:
                continue
            feedback = ""
            for attempt in range(1, attempts + 1):
                print(f"{alias}: situation {number}/10, attempt {attempt}", flush=True)
                started = time.monotonic()
                record = {"situation": number, "attempt": attempt, "accepted": False}
                try:
                    reply = client.chat(
                        model,
                        [
                            {
                                "role": "user",
                                "content": PROMPT.format(number=number, situation=situation)
                                + feedback,
                            }
                        ],
                        Batch,
                        {**OPTIONS, "seed": 13 + number * 10 + attempt},
                    )
                    record["samples"] = reply.parsed.model_dump()["samples"]
                    problems = check_batch(reply.parsed, number, seen)
                except OllamaError as error:
                    problems = [str(error)]
                record.update(problems=problems, wall_seconds=time.monotonic() - started)
                record["accepted"] = not problems
                history.append(record)
                write_json(folder / "attempts.json", history)
                if not problems:
                    accepted.extend(reply.parsed.samples)
                    seen.update(query_key(row.query) for row in reply.parsed.samples)
                    write_json(folder / "samples.json", [row.model_dump() for row in accepted])
                    break
                print("  Rejected: " + "; ".join(problems), flush=True)
                feedback = "\nYour next batch must fix these issues:\n" + "\n".join(problems)
            else:
                print(
                    f"{alias}: situation {number} still failed; retaining other batches.",
                    flush=True,
                )
    finally:
        ollama_command("stop", model)


def report(output: Path, aliases: list[str]) -> list[dict]:
    summaries, review, key = [], [], {}
    for alias in aliases:
        folder = output / alias
        rows = read_json(folder / "samples.json", [])
        history = read_json(folder / "attempts.json", [])
        first = {}
        for attempt in history:
            first.setdefault(attempt["situation"], attempt)
        summaries.append(
            {
                "model": alias,
                "samples": len(rows),
                "first_pass_batches": sum(row["accepted"] for row in first.values()),
                "batches_attempted": len(first),
                "attempts": len(history),
                "wall_seconds_including_retries": round(
                    sum(row["wall_seconds"] for row in history), 2
                ),
                "error": read_json(folder / "error.json", {}).get("error"),
                "provenance": "llm-pilot",
            }
        )
        for index, row in enumerate(rows):
            review.append({**row, "_identity": f"{alias}:{index}"})
    random.Random(13).shuffle(review)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_id",
                "situation",
                "style",
                "person",
                "query",
                "naturalness_1_to_5",
                "matches_need_y_n",
                "distinct_need_y_n",
                "notes",
            ],
        )
        writer.writeheader()
        for index, row in enumerate(review, 1):
            identity = row.pop("_identity")
            row["sample_id"] = f"sample-{index:03}"
            key[row["sample_id"]] = identity
            writer.writerow(row)
    write_json(output / "review_key.json", key)
    write_json(output / "summary.json", summaries)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", choices=MODELS, default=["qwen35", "sarvam-m", "sarvam30"]
    )
    parser.add_argument("--prompt", type=Path, default=ROOT / "prompts/pilot.txt")
    parser.add_argument("--output", type=Path, default=ROOT / "data/pilot_comparison/v2")
    parser.add_argument("--attempts", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--pull-missing", action="store_true")
    arguments = parser.parse_args()
    source, situations = load_situations(arguments.prompt)
    # An explicit direct transport avoids routing localhost requests through an env proxy.
    with OllamaClient(
        base_url=LOCAL_URL, timeout_seconds=900, max_attempts=1, transport=httpx.HTTPTransport()
    ) as client:
        for alias in arguments.models:
            try:
                run_model(
                    client,
                    alias,
                    source,
                    situations,
                    arguments.output,
                    arguments.attempts,
                    arguments.pull_missing,
                )
                (arguments.output / alias / "error.json").unlink(missing_ok=True)
            except (
                OllamaError,
                httpx.HTTPError,
                OSError,
                ValueError,
                subprocess.CalledProcessError,
            ) as error:
                write_json(arguments.output / alias / "error.json", {"error": str(error)})
                print(f"{alias}: {error}", flush=True)
    summaries = report(arguments.output, arguments.models)
    print(json.dumps(summaries, indent=2))
    print(f"Review samples in {arguments.output / 'review.csv'}")
    if any(row["samples"] != 50 or row["error"] for row in summaries):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
