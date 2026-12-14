"""The ``hs`` command: one front door to every step of the project.

This file reads arguments and calls the modules that do the work. The groups follow
the order of the work, and docs/HOW_TO_RUN.md walks through them.

Three choices shape it:

* Modules are imported inside each command. Many need torch, gradio or fastapi, which
  are optional extras, and ``hs corpus build`` must not depend on any of them.
* A command a module already offers forwards its arguments there. Each option is then
  declared once, and ``hs serve export --help`` shows the module's own help.
* ``corpus fetch`` and ``corpus build`` hold the little logic no module owns: which
  sources may run, and protecting the files people have already judged against.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

# Imported first and for its side effect: it turns ONNX Runtime telemetry off, which works
# only if it happens before anything imports onnxruntime.
import hinglish_search.serve  # noqa: F401
from hinglish_search.paths import (
    CORPUS_DIR,
    CORPUS_RAW_DIR,
    DOCS_PATH,
    MODELS,
    PILOT_DIR,
    PROXY_DIR,
    RESULTS,
    SOURCES_PATH,
    TESTSET_DIR,
)

if TYPE_CHECKING:
    from hinglish_search.corpus.sources import SourceAdapter
    from hinglish_search.schema import Source

DEFAULT_HELDOUT = "dgca"  # the whole-source hold-out; see docs/DECISIONS.md
# KCC is held out of training whatever the options say. It must never reach the generator.
ALWAYS_HELD_OUT = ("kcc",)
MAX_DOCUMENTS = 2000  # the plan's ceiling, reported and never trimmed to
REPORT_NAME = "build_report.json"
DEFAULT_RUN = "v1"
DEMO_DIR = MODELS / "demo"

# Arguments stay untouched, --help included, for the module's own command to read.
FORWARD = {"allow_extra_args": True, "ignore_unknown_options": True}

app = typer.Typer(
    name="hs", help="Hinglish Search, step by step.", no_args_is_help=True, add_completion=False
)
corpus_app = typer.Typer(help="Collect documents and build the corpus.", no_args_is_help=True)
testset_app = typer.Typer(help="Freeze the human test set and check it.", no_args_is_help=True)
eval_app = typer.Typer(help="Score systems and write reports.", no_args_is_help=True)
gen_app = typer.Typer(help="Generate training queries locally.", no_args_is_help=True)
train_app = typer.Typer(help="Fine-tune the model.", no_args_is_help=True)
serve_app = typer.Typer(help="Export to ONNX int8 and measure it.", no_args_is_help=True)
proxy_app = typer.Typer(help="Fetch the proxy query sets.", no_args_is_help=True)

for name, group in (
    ("corpus", corpus_app),
    ("testset", testset_app),
    ("eval", eval_app),
    ("gen", gen_app),
    ("train", train_app),
    ("serve", serve_app),
    ("proxy", proxy_app),
):
    app.add_typer(group, name=name)

CorpusDir = Annotated[Path, typer.Option(help="The corpus folder.")]
SetName = Annotated[
    str, typer.Option("--set", help="testset, pilot, a set in data/proxy, or a folder.")
]
Split = Annotated[str | None, typer.Option(help="Keep only dev or test queries.")]
ResultsDir = Annotated[Path, typer.Option(help="Where result folders live.")]
RunName = Annotated[str, typer.Option("--run", help="The name of this generation run.")]


@contextmanager
def _refusing(*errors: type[Exception]) -> Iterator[None]:
    """Show an expected refusal as one line, in the words of the rule that refused."""
    try:
        yield
    except errors as error:
        typer.echo(f"Refused: {error}", err=True)
        raise typer.Exit(code=1) from error


def _forward(main: Callable[..., None], context: typer.Context) -> None:
    """Run a function written for ``typer.run`` with the arguments given to ``hs``."""
    command = typer.Typer(add_completion=False)
    command.command()(main)
    command(args=context.args, prog_name=context.command_path)


def _annotate(args: list[str]) -> None:
    from hinglish_search.annotate.cli import app as annotate_app

    annotate_app(args=args, prog_name="hs annotate")


def _gen(args: list[str]) -> None:
    from hinglish_search.gen.__main__ import app as generator_app

    generator_app(args=args, prog_name="hs gen")


def _set_dir(name: str) -> Path:
    """A query set's folder, from a known name or a path."""
    known = {"testset": TESTSET_DIR, "pilot": PILOT_DIR}
    if name in known:
        return known[name]
    for folder in (PROXY_DIR / name, Path(name)):
        if folder.is_dir():
            return folder
    raise typer.BadParameter(f"{name} is not testset, pilot, a set in data/proxy or a folder")


def _skip_reason(adapter: SourceAdapter, named: bool) -> str | None:
    """Why a source must not run now, or None if it may.

    Naming a source is how a disabled one gets turned on. Nothing else could ever run
    KCC, which is off only because it needs a key.
    """
    if not adapter.enabled_by_default and not named:
        return "disabled by default, so name it with --source to fetch it"
    missing = [variable for variable in adapter.requires_env if not os.environ.get(variable)]
    return f"needs {', '.join(missing)}" if missing else None


def _source_record(adapter: SourceAdapter, raw_path: Path) -> Source:
    """The adapter's licence record, dated by the raw file.

    An adapter learns its snapshot date while collecting, and that does not outlive
    the process. The raw file is what remembers when the text was fetched.
    """
    from hinglish_search.schema import Doc, read_jsonl

    dates = [doc.retrieved_on for doc in read_jsonl(raw_path, Doc) if doc.retrieved_on]
    if not dates:
        return adapter.source
    return adapter.source.model_copy(update={"retrieved_on": max(dates)})


def _require_unpinned(built: Path, testset_dir: Path) -> None:
    """Refuse a build that differs from the corpus the test set was pooled on.

    Judgments are tied to that exact file, and there is no undo. A rebuild that gives
    the same bytes changes nothing, so it passes.
    """
    from hinglish_search.annotate.store import POOL_META_NAME
    from hinglish_search.testset import MANIFEST_NAME

    digest = hashlib.sha256(built.read_bytes()).hexdigest()
    for name in (POOL_META_NAME, MANIFEST_NAME):
        path = testset_dir / name
        recorded = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if recorded.get("corpus_sha256", digest) != digest:
            typer.echo(
                f"Refused: {path} was made on a different corpus, so this build would stop "
                "judging and fail the gate. The old corpus is untouched. Pass --force only "
                "if you mean to pool and judge again.",
                err=True,
            )
            raise typer.Exit(code=1)


@corpus_app.command("fetch")
def corpus_fetch(
    source: Annotated[
        list[str] | None, typer.Option(help="Fetch only this source. Repeat for several.")
    ] = None,
    corpus_dir: CorpusDir = CORPUS_DIR,
) -> None:
    """Collect each enabled source into one raw file, skipping any that cannot run."""
    from hinglish_search.corpus.fetch import FetchError, PoliteClient
    from hinglish_search.corpus.sources import discover_adapters
    from hinglish_search.schema import write_jsonl

    adapters = discover_adapters()
    unknown = sorted(set(source or ()) - set(adapters))
    if unknown:
        raise typer.BadParameter(f"unknown sources {unknown}; known: {sorted(adapters)}")

    failed: list[str] = []
    with PoliteClient() as client:
        for name in source or sorted(adapters):
            reason = _skip_reason(adapters[name], named=bool(source))
            if reason:
                typer.echo(f"Skipped {name}: {reason}.")
                continue
            # Listed first, so a failure halfway leaves the last good raw file whole.
            try:
                docs = list(adapters[name].collect(client))
            except (FetchError, PermissionError, ValueError) as error:
                typer.echo(f"Failed {name}: {error}", err=True)
                failed.append(name)
                continue
            if not docs:
                typer.echo(f"Failed {name}: collected nothing, so the raw file stays.", err=True)
                failed.append(name)
                continue
            write_jsonl(corpus_dir / CORPUS_RAW_DIR.name / f"{name}.jsonl", docs)
            typer.echo(f"{name}: {len(docs)} documents.")
    if failed:
        raise typer.Exit(code=1)


@corpus_app.command("build")
def corpus_build(
    heldout: Annotated[
        list[str] | None,
        typer.Option(help=f"A whole source to hold out. Default: {DEFAULT_HELDOUT}."),
    ] = None,
    corpus_dir: CorpusDir = CORPUS_DIR,
    force: Annotated[
        bool, typer.Option(help="Replace the corpus even if a test set was pooled on it.")
    ] = False,
) -> None:
    """Build docs.jsonl and sources.jsonl from every source that has a raw file."""
    from hinglish_search.corpus.build import build_corpus
    from hinglish_search.corpus.sources import discover_adapters
    from hinglish_search.schema import write_jsonl

    adapters = discover_adapters()
    raw_dir = corpus_dir / CORPUS_RAW_DIR.name
    names = [name for name in sorted(adapters) if (raw_dir / f"{name}.jsonl").exists()]
    if not names:
        typer.echo(f"Refused: no raw files in {raw_dir}. Run hs corpus fetch first.", err=True)
        raise typer.Exit(code=1)
    for path in sorted(raw_dir.glob("*.jsonl")):
        if path.stem not in adapters:
            typer.echo(f"Skipped {path.stem}: no adapter, so no licence record.")

    held = [*(heldout or [DEFAULT_HELDOUT]), *(n for n in ALWAYS_HELD_OUT if n in names)]
    # Built aside and moved in last, so a refused build leaves every old file in place.
    with tempfile.TemporaryDirectory(dir=corpus_dir) as folder:
        work = Path(folder)
        with _refusing(ValueError):
            report = build_corpus(names, held, raw_dir, work / DOCS_PATH.name, work / REPORT_NAME)
        if not force:
            _require_unpinned(work / DOCS_PATH.name, corpus_dir.parent / TESTSET_DIR.name)
        for path in work.iterdir():
            path.replace(corpus_dir / path.name)

    records = [_source_record(adapters[name], raw_dir / f"{name}.jsonl") for name in names]
    write_jsonl(corpus_dir / SOURCES_PATH.name, records)
    typer.echo(json.dumps(asdict(report), indent=2))
    if report.documents > MAX_DOCUMENTS:
        typer.echo(f"Over the plan: {report.documents} documents, ceiling {MAX_DOCUMENTS}.")


@testset_app.command("coverage", context_settings=FORWARD, add_help_option=False)
def testset_coverage(context: typer.Context) -> None:
    """Show progress against the targets. For the owner: do not show writers."""
    _annotate(["coverage", *context.args])


@testset_app.command("freeze-queries")
def testset_freeze_queries(
    version: Annotated[str, typer.Option(help="The version being frozen, such as v1.0.")],
    data_dir: Annotated[Path, typer.Option(help="The test set folder.")] = TESTSET_DIR,
) -> None:
    """Fingerprint the queries. Writing ends here and pooling can begin."""
    _annotate(["freeze-queries", version, "--data-dir", str(data_dir)])


@testset_app.command("pool", context_settings=FORWARD, add_help_option=False)
def testset_pool(context: typer.Context) -> None:
    """Pool the top documents for every frozen query."""
    _annotate(["pool", *context.args])


@testset_app.command("freeze-judgments", context_settings=FORWARD, add_help_option=False)
def testset_freeze_judgments(context: typer.Context) -> None:
    """Split the set and fingerprint everything. Judging ends here."""
    _annotate(["freeze-judgments", *context.args])


@testset_app.command("gate")
def testset_gate(set_name: SetName = "testset") -> None:
    """Say whether scores on a query set may be published. Exits 1 if they may not."""
    from hinglish_search.eval.querysets import DOCS_NAME
    from hinglish_search.testset import check_gate

    set_dir = _set_dir(set_name)
    own_docs = set_dir / DOCS_NAME
    gate = check_gate(set_dir, own_docs if own_docs.exists() else DOCS_PATH)
    typer.echo(gate.stamp)
    if not gate.publishable:
        raise typer.Exit(code=1)


@app.command(context_settings=FORWARD, add_help_option=False)
def annotate(context: typer.Context) -> None:
    """Start the test set app, or run one of its commands, such as import-csv."""
    _annotate(context.args or ["serve"])


@eval_app.command("run")
def eval_run(
    model: Annotated[
        list[str], typer.Option(help="A system in configs/models.yaml. Repeat for several.")
    ],
    set_name: SetName,
    split: Split = None,
    results_dir: ResultsDir = RESULTS,
) -> None:
    """Score named systems on a query set and save one result file for each."""
    from hinglish_search.eval.retrievers import Unavailable
    from hinglish_search.eval.runner import run_specs

    with _refusing(FileNotFoundError, KeyError, Unavailable, ValueError):
        paths = run_specs(_set_dir(set_name), model, split, results_dir)
    for path in paths:
        typer.echo(path)


@eval_app.command("baselines")
def eval_baselines(
    set_name: SetName,
    split: Split = None,
    results_dir: ResultsDir = RESULTS,
) -> None:
    """Score every baseline that can run here. The rest are skipped with a warning."""
    from hinglish_search.eval.runner import run_specs

    with _refusing(FileNotFoundError, ValueError):
        paths = run_specs(_set_dir(set_name), None, split, results_dir, baselines_only=True)
    for path in paths:
        typer.echo(path)


@eval_app.command("report")
def eval_report(
    set_name: SetName,
    split: Split = None,
    model: Annotated[str | None, typer.Option(help="The trained system to judge.")] = None,
    results_dir: ResultsDir = RESULTS,
) -> None:
    """Write REPORT.md and the headline chart from saved results."""
    from hinglish_search.eval.report import write_report

    name = Path(set_name).name
    with _refusing(FileNotFoundError, ValueError):
        typer.echo(write_report(f"{name}-{split}" if split else name, model, results_dir))


@gen_app.command("estimate", context_settings=FORWARD, add_help_option=False)
def gen_estimate(context: typer.Context) -> None:
    """Time a small batch and project the full run."""
    _gen(["estimate", *context.args])


@gen_app.command("run")
def gen_run(
    run: RunName = DEFAULT_RUN,
    limit: Annotated[int | None, typer.Option(help="Stop after this many documents.")] = None,
    model: Annotated[str | None, typer.Option(help="Default: configs/generator.yaml.")] = None,
) -> None:
    """Generate queries, then add attested spelling variation. Safe to stop and restart."""
    from hinglish_search.gen import __main__ as generator
    from hinglish_search.gen.ollama import OllamaError

    # The file comes first, so a failed download cannot waste hours of generation.
    generator.fetch_xlit_command()
    with _refusing(FileNotFoundError, OllamaError):
        generator.generate(run, limit, model=model)
    generator.noise(run)


@gen_app.command("clean")
def gen_clean(run: RunName = DEFAULT_RUN, public_benchmarks: bool = False) -> None:
    """Dedupe, remove leaks and write the training set and the QA sample."""
    from hinglish_search.gen import __main__ as generator

    with _refusing(FileNotFoundError, ValueError):
        generator.clean(run, public_benchmarks=public_benchmarks)


@gen_app.command("check", context_settings=FORWARD, add_help_option=False)
def gen_check(context: typer.Context) -> None:
    """Report realism numbers for a rows file. Exits 1 if any limit is missed."""
    _gen(["check", *context.args])


@train_app.command("prepare", context_settings=FORWARD, add_help_option=False)
def train_prepare(context: typer.Context) -> None:
    """Write data/train/rows.jsonl: each query, its document and its hard negatives."""
    from hinglish_search.train.prepare import app as prepare_app

    prepare_app(args=context.args, prog_name="hs train prepare")


@train_app.command("run", context_settings=FORWARD, add_help_option=False)
def train_run(context: typer.Context) -> None:
    """Train one run, keep the best epoch on dev and append it to runs/log.jsonl."""
    from hinglish_search.train.finetune import app as finetune_app

    finetune_app(args=context.args, prog_name="hs train run")


@train_app.command("regression")
def train_regression(
    run: Annotated[
        str | None, typer.Option(help="A folder in models/. Default: the config's.")
    ] = None,
    config: Annotated[Path | None, typer.Option(help="A file like configs/train.yaml.")] = None,
) -> None:
    """Compare a saved model with its base on English and Hindi. Flags a drop, never fails."""
    from hinglish_search.train.config import TRAIN_CONFIG_PATH, load_train_config
    from hinglish_search.train.finetune import recheck_regression

    settings = load_train_config(config or TRAIN_CONFIG_PATH)
    model_dir = MODELS / (run or settings.run_name)
    typer.echo(json.dumps(recheck_regression(settings, model_dir), indent=2))


@serve_app.command("export", context_settings=FORWARD, add_help_option=False)
def serve_export(context: typer.Context) -> None:
    """Export a model to ONNX int8."""
    from hinglish_search.serve.export import main

    _forward(main, context)


@serve_app.command("verify", context_settings=FORWARD, add_help_option=False)
def serve_verify(context: typer.Context) -> None:
    """Check on dev that quantizing cost no accuracy. Exits 1 if it did."""
    from hinglish_search.serve.verify import main

    _forward(main, context)


@serve_app.command("latency", context_settings=FORWARD, add_help_option=False)
def serve_latency(context: typer.Context) -> None:
    """Measure query encoding latency on this machine."""
    from hinglish_search.serve.latency import main

    _forward(main, context)


@app.command()
def demo(
    folder: Annotated[Path, typer.Argument(help="The built demo folder.")] = DEMO_DIR,
    panel: Annotated[
        list[str] | None,
        typer.Option(help="id=export_folder, one per panel. Builds the folder first."),
    ] = None,
) -> None:
    """Start the side-by-side demo, building its folder first if panels are given."""
    if panel:
        from hinglish_search.serve.demo_build import main as build_demo

        build_demo(folder, panel)
    app_file = folder / "app.py"
    if not app_file.exists():
        typer.echo(f"Refused: no demo in {folder}. Pass --panel for each panel.", err=True)
        raise typer.Exit(code=1)
    # A process of its own, so it runs from the built folder and never loads torch.
    finished = subprocess.run([sys.executable, str(app_file)], check=False)
    raise typer.Exit(code=finished.returncode)


@proxy_app.command("fetch")
def proxy_fetch() -> None:
    """Build the proxy sets and the style reference. Fetched here, never rehosted."""
    from hinglish_search.proxy.__main__ import main

    main()


if __name__ == "__main__":
    app()
