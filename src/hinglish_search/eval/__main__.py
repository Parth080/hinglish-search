"""Command line for the evaluation harness.

    python -m hinglish_search.eval run data/pilot --spec bm25-word --spec bm25-char
    python -m hinglish_search.eval run data/testset --split test --all
    python -m hinglish_search.eval report testset-test --model my-model

Set HF_HOME to reuse downloaded models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from hinglish_search.eval.report import write_report
from hinglish_search.eval.runner import run_specs
from hinglish_search.paths import RESULTS

app = typer.Typer(add_completion=False, no_args_is_help=True)

ResultsDir = Annotated[Path, typer.Option(help="Where result folders live.")]


@app.command()
def run(
    query_set: Path,
    spec: Annotated[
        list[str] | None, typer.Option(help="A system to score. Repeat for several.")
    ] = None,
    all_specs: Annotated[
        bool, typer.Option("--all", help="Score every system that can run here.")
    ] = False,
    split: Annotated[str | None, typer.Option(help="Keep only dev or test queries.")] = None,
    results_dir: ResultsDir = RESULTS,
) -> None:
    """Score systems on a query set and save one result file for each."""
    if bool(spec) == all_specs:
        raise typer.BadParameter("name systems with --spec, or pass --all")
    for path in run_specs(query_set, None if all_specs else spec, split, results_dir):
        typer.echo(path)


@app.command()
def report(
    set_name: str,
    model: Annotated[str | None, typer.Option(help="The trained system to judge.")] = None,
    results_dir: ResultsDir = RESULTS,
) -> None:
    """Write REPORT.md and the headline chart from saved results."""
    typer.echo(write_report(set_name, model, results_dir))


if __name__ == "__main__":
    app()
