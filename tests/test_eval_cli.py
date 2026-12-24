import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from hinglish_search.eval import __main__ as cli

TINY = Path(__file__).parent / "fixtures" / "eval" / "tiny"
runner = CliRunner()


def test_run_then_report_writes_results_and_a_report(tmp_path: Path) -> None:
    outcome = runner.invoke(
        cli.app,
        [
            "run",
            str(TINY),
            "--spec",
            "bm25-word",
            "--spec",
            "bm25-char",
            "--split",
            "test",
            "--results-dir",
            str(tmp_path),
        ],
    )
    assert outcome.exit_code == 0, outcome.output
    saved = json.loads((tmp_path / "tiny-test" / "bm25-char.json").read_text(encoding="utf-8"))
    assert saved["overall"]["n"] == 6

    outcome = runner.invoke(
        cli.app, ["report", "tiny-test", "--model", "bm25-char", "--results-dir", str(tmp_path)]
    )
    assert outcome.exit_code == 0, outcome.output
    report = (tmp_path / "tiny-test" / "REPORT.md").read_text(encoding="utf-8")
    assert report.startswith("# Not a benchmark")
    assert (tmp_path / "tiny-test" / "headline.png").exists()


@pytest.mark.parametrize(
    "selection",
    [
        [],  # neither
        ["--all", "--spec", "bm25-word"],  # both
    ],
)
def test_run_needs_exactly_one_way_to_choose_systems(tmp_path: Path, selection: list[str]) -> None:
    outcome = runner.invoke(cli.app, ["run", str(TINY), *selection, "--results-dir", str(tmp_path)])
    assert outcome.exit_code != 0
    assert not (tmp_path / "tiny").exists()


def test_all_means_every_system_with_no_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple] = []

    def record(set_dir: Path, names: object, split: object, results_dir: Path) -> list[Path]:
        calls.append((names, split))
        return []

    monkeypatch.setattr(cli, "run_specs", record)
    outcome = runner.invoke(cli.app, ["run", str(TINY), "--all", "--split", "dev"])
    assert outcome.exit_code == 0, outcome.output
    assert calls == [(None, "dev")]
