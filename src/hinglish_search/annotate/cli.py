"""Commands around the web app, in the order the work happens.

Freezing and pooling live here and not on the page. They are one person's deliberate
decisions, and a friend exploring the page must not be able to take them by accident.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
import uvicorn

from hinglish_search.annotate.agreement import agreement_report, format_agreement
from hinglish_search.annotate.app import create_app
from hinglish_search.annotate.coverage import MEDIQ_TOKENS_PATH, build_report, format_report
from hinglish_search.annotate.forms import (
    FORMS_DIR_NAME,
    PER_WRITER,
    AllocationError,
    allocation_path,
    apps_script,
    coverage_counts,
    import_form,
    read_allocation,
    write_allocation,
)
from hinglish_search.annotate.importer import import_csv
from hinglish_search.annotate.pool import DEFAULT_RETRIEVERS, configured_retrievers, write_pool
from hinglish_search.annotate.store import Refused, StageError, Store
from hinglish_search.annotate.writing import writers_without_grant
from hinglish_search.paths import DOCS_PATH, TESTSET_DIR
from hinglish_search.testset import freeze_judgments, freeze_queries

HOST = "127.0.0.1"  # a constant, not an option: this app has no login and must stay local
PORT = 8765

app = typer.Typer(help="Write, judge and check the human test set.", no_args_is_help=True)

DataDir = Annotated[Path, typer.Option("--data-dir", help="The test set folder.")]
DocsPath = Annotated[Path, typer.Option("--docs", help="The corpus file.")]


def _refuse(error: Exception) -> typer.Exit:
    typer.echo(f"Refused: {error}", err=True)
    return typer.Exit(code=1)


@app.command()
def serve(
    data_dir: DataDir = TESTSET_DIR,
    docs: DocsPath = DOCS_PATH,
    port: Annotated[int, typer.Option(help="The port on 127.0.0.1.")] = PORT,
) -> None:
    """Start the app, reachable from this machine only."""
    typer.echo(f"Open http://{HOST}:{port}")
    uvicorn.run(create_app(data_dir, docs), host=HOST, port=port, log_level="warning")


@app.command("allocate")
def allocate_command(
    seed: Annotated[int, typer.Option(help="Seed for the random split. Saved with it.")] = 20261125,
    data_dir: DataDir = TESTSET_DIR,
) -> None:
    """Give each writer code A to E a random set of situations. Run once."""
    try:
        record = write_allocation(data_dir, seed)
    except (Refused, AllocationError) as error:
        raise _refuse(error) from error
    counts = coverage_counts(record["assignment"])
    typer.echo(f"Wrote {allocation_path(data_dir)} with seed {seed}.")
    typer.echo(f"Each writer has {PER_WRITER} situations.")
    typer.echo(f"Each situation goes to {min(counts.values())} to {max(counts.values())} writers.")


@app.command("forms")
def forms_command(data_dir: DataDir = TESTSET_DIR) -> None:
    """Write the Google Apps Script that creates one form per writer."""
    try:
        assignment = read_allocation(data_dir)
    except Refused as error:
        raise _refuse(error) from error
    path = data_dir / FORMS_DIR_NAME / "create_forms.gs"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(apps_script(assignment), encoding="utf-8")
    typer.echo(f"Wrote {path}.")
    typer.echo("Paste it into script.google.com, then run createAllForms once.")


@app.command("import-form")
def import_form_command(
    path: Path,
    writer: Annotated[str, typer.Option(help="The writer code the form belongs to, A to E.")],
    data_dir: DataDir = TESTSET_DIR,
) -> None:
    """Add one writer's form answers. Importing the same file twice is safe."""
    try:
        report = import_form(
            Store(data_dir),
            writer.strip().upper(),
            path.read_text(encoding="utf-8"),
            read_allocation(data_dir),
        )
    except (Refused, StageError) as error:
        raise _refuse(error) from error
    typer.echo(report.summary())


@app.command("import-csv")
def import_csv_command(
    path: Path,
    data_dir: DataDir = TESTSET_DIR,
    grants_held: Annotated[
        bool, typer.Option(help="You hold a written CC BY 4.0 grant from every writer in the file.")
    ] = False,
) -> None:
    """Add the rows of a Google Form CSV. Importing the same file twice is safe."""
    try:
        report = import_csv(Store(data_dir), path.read_text(encoding="utf-8"), grants_held)
    except (Refused, StageError) as error:
        raise _refuse(error) from error
    typer.echo(report.summary())


@app.command("freeze-queries")
def freeze_queries_command(version: str, data_dir: DataDir = TESTSET_DIR) -> None:
    """Fingerprint the queries. Writing ends here and pooling can begin."""
    store = Store(data_dir)
    with store.locked():
        missing = writers_without_grant(store)
        if missing:
            raise _refuse(Refused(f"no CC BY 4.0 grant from: {', '.join(missing)}"))
        try:
            manifest = freeze_queries(version, store.directory)
        except (FileExistsError, FileNotFoundError, ValueError) as error:
            raise _refuse(error) from error
    typer.echo(f"Froze {manifest['n_queries']} queries as {version}.")


@app.command()
def pool(
    data_dir: DataDir = TESTSET_DIR,
    docs: DocsPath = DOCS_PATH,
    retriever: Annotated[
        list[str] | None,
        typer.Option(help="A retriever from configs/models.yaml. Repeat it. Default: the five."),
    ] = None,
    overwrite: Annotated[bool, typer.Option(help="Replace an existing pool.")] = False,
) -> None:
    """Pool the top documents for every frozen query."""
    names = retriever or list(DEFAULT_RETRIEVERS)
    try:
        record = write_pool(
            Store(data_dir), configured_retrievers(names), names, docs, overwrite=overwrite
        )
    except (StageError, ValueError) as error:
        raise _refuse(error) from error
    typer.echo(f"Pooled {record['n_pairs']} pairs for {record['n_queries']} queries.")


@app.command()
def agreement(data_dir: DataDir = TESTSET_DIR) -> None:
    """Compare the two judges with Cohen's kappa."""
    try:
        report = agreement_report(Store(data_dir))
    except ValueError as error:
        raise _refuse(error) from error
    typer.echo(format_agreement(report))


@app.command()
def coverage(
    data_dir: DataDir = TESTSET_DIR,
    docs: DocsPath = DOCS_PATH,
    reference: Annotated[
        Path, typer.Option(help="Reference token table. Skipped if the file is missing.")
    ] = MEDIQ_TOKENS_PATH,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """Show progress against the targets. For the owner: do not show writers."""
    report = build_report(Store(data_dir), docs, reference)
    if as_json:
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        typer.echo(format_report(report))


@app.command("freeze-judgments")
def freeze_judgments_command(data_dir: DataDir = TESTSET_DIR, docs: DocsPath = DOCS_PATH) -> None:
    """Split the set and fingerprint everything. Judging ends here."""
    store = Store(data_dir)
    with store.locked():
        try:
            manifest = freeze_judgments(store.directory, docs)
        except (FileNotFoundError, ValueError) as error:
            raise _refuse(error) from error
    typer.echo(f"Froze {manifest['n_dev']} dev and {manifest['n_test']} test queries.")
