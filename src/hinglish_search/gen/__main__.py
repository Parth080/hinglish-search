"""Command line for the generator: ``python -m hinglish_search.gen <command>``.

The usual order is ``fetch-xlit``, ``estimate``, ``generate``, ``noise``, ``clean``
and ``check``.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import typer

from hinglish_search.corpus.fetch import PoliteClient
from hinglish_search.gen.checks import find_problems, realism_report
from hinglish_search.gen.clean import CLEAN_PATH, clean_run, describe
from hinglish_search.gen.config import CONFIG_PATH, load_config
from hinglish_search.gen.generate import (
    RAW_DIR,
    estimate_run,
    generate_run,
    load_train_docs,
    run_path,
)
from hinglish_search.gen.ollama import OllamaClient
from hinglish_search.gen.style_noise import build_rules, noise_rows
from hinglish_search.gen.xlit import XLIT_PATH, english_vocabulary, fetch_xlit, load_variants
from hinglish_search.paths import DOCS_PATH
from hinglish_search.proxy.common import HTTP_CACHE_DIR
from hinglish_search.schema import Doc, TrainQuery, read_jsonl, write_jsonl

app = typer.Typer(add_completion=False, no_args_is_help=True)


def noised_path(run: str, raw_dir: Path = RAW_DIR) -> Path:
    return Path(raw_dir) / f"{run}.noised.jsonl"


def _print_json(payload: object) -> None:
    typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))


@app.command("fetch-xlit")
def fetch_xlit_command() -> None:
    """Download the AI4Bharat Xlit Hindi file."""
    with PoliteClient(cache_dir=HTTP_CACHE_DIR) as client:
        typer.echo(fetch_xlit(client))


@app.command()
def estimate(
    sample: int = 5,
    docs: Path = DOCS_PATH,
    model: str | None = None,
    config_path: Path = CONFIG_PATH,
) -> None:
    """Time a small batch and project the full run."""
    config = load_config(config_path)
    with OllamaClient(timeout_seconds=config.timeout_seconds) as client:
        result = estimate_run(
            load_train_docs(docs), client, model or config.model, config.options, sample
        )
    _print_json(asdict(result))


@app.command()
def generate(
    run: str,
    limit: int | None = None,
    docs: Path = DOCS_PATH,
    model: str | None = None,
    raw_dir: Path = RAW_DIR,
    config_path: Path = CONFIG_PATH,
) -> None:
    """Generate queries for training documents. Safe to stop and restart."""
    config = load_config(config_path)
    with OllamaClient(timeout_seconds=config.timeout_seconds) as client:
        report = generate_run(
            load_train_docs(docs),
            client,
            model or config.model,
            run,
            config.options,
            raw_dir=raw_dir,
            limit=limit,
            max_consecutive_failures=config.max_consecutive_failures,
        )
    _print_json(asdict(report))


@app.command()
def noise(
    run: str,
    raw_dir: Path = RAW_DIR,
    docs: Path = DOCS_PATH,
    config_path: Path = CONFIG_PATH,
) -> None:
    """Apply human-attested spelling variation to a run. Rerunning gives the same file."""
    config = load_config(config_path)
    variants = load_variants(XLIT_PATH, english_vocabulary(read_jsonl(docs, Doc)))
    rules = build_rules(config.style_noise, variants)
    rows = read_jsonl(run_path(run, raw_dir), TrainQuery)
    noised = noise_rows(rows, rules)
    target = noised_path(run, raw_dir)
    write_jsonl(target, noised)
    changed = sum(before.text != after.text for before, after in zip(rows, noised))
    typer.echo(f"{target}: {len(noised)} rows, {changed} changed")


@app.command()
def clean(
    run: str, raw_dir: Path = RAW_DIR, docs: Path = DOCS_PATH, public_benchmarks: bool = False
) -> None:
    """Dedupe, remove leaks and write the training set and the QA sample."""
    typer.echo(
        describe(
            clean_run(
                noised_path(run, raw_dir), docs_path=docs, public_benchmarks=public_benchmarks
            )
        )
    )


@app.command()
def check(
    rows: Path = CLEAN_PATH,
    docs: Path = DOCS_PATH,
    config_path: Path = CONFIG_PATH,
) -> None:
    """Report realism numbers for a rows file. Exits 1 if any limit is missed."""
    config = load_config(config_path)
    by_id = {doc.doc_id: doc for doc in read_jsonl(docs, Doc)}
    report = realism_report(read_jsonl(rows, TrainQuery), by_id, config)
    _print_json(report)
    problems = find_problems(report, config.limits)
    for problem in problems:
        typer.echo(f"PROBLEM: {problem}")
    raise typer.Exit(code=1 if problems else 0)


if __name__ == "__main__":
    app()
