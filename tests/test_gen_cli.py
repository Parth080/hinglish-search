import json
from pathlib import Path

from typer.testing import CliRunner

from hinglish_search.gen import __main__ as cli
from hinglish_search.gen.__main__ import app, noised_path
from hinglish_search.gen.generate import run_path
from hinglish_search.schema import Doc, TrainQuery, read_jsonl, write_jsonl

DOCS_FIXTURE = Path(__file__).parent / "fixtures" / "gen" / "docs.jsonl"
runner = CliRunner()


def rows(count: int) -> list[TrainQuery]:
    return [
        TrainQuery(
            text=f"refund nahi aaya hai sawal {index}",
            doc_id="tax-1",
            style="casual",
            generator="g",
            prompt_version="v1",
        )
        for index in range(count)
    ]


def test_every_step_has_a_command():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("fetch-xlit", "estimate", "generate", "noise", "clean", "check"):
        assert command in result.stdout


def test_noise_writes_beside_the_raw_run_and_can_be_rerun(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load_variants", lambda *_: {})
    write_jsonl(run_path("r", tmp_path), rows(20))
    command = ["noise", "r", "--raw-dir", str(tmp_path), "--docs", str(DOCS_FIXTURE)]

    first = runner.invoke(app, command)
    assert first.exit_code == 0, first.output
    target = noised_path("r", tmp_path)
    assert target.name == "r.noised.jsonl"
    before = target.read_bytes()
    assert len(read_jsonl(target, TrainQuery)) == 20
    assert read_jsonl(target, TrainQuery) != rows(20)

    runner.invoke(app, command)
    assert target.read_bytes() == before


def test_noise_protects_the_corpus_english_words(tmp_path, monkeypatch):
    seen: list[frozenset[str]] = []

    def spy(_path, english_words):
        seen.append(english_words)
        return {}

    monkeypatch.setattr(cli, "load_variants", spy)
    write_jsonl(run_path("r", tmp_path), rows(1))
    runner.invoke(app, ["noise", "r", "--raw-dir", str(tmp_path), "--docs", str(DOCS_FIXTURE)])
    assert "password" in seen[0]


def test_check_exits_with_failure_when_a_limit_is_missed(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, rows(5))
    result = runner.invoke(app, ["check", "--rows", str(path), "--docs", str(DOCS_FIXTURE)])
    assert result.exit_code == 1
    assert "PROBLEM:" in result.stdout


def test_check_prints_the_numbers_as_json(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, rows(5))
    result = runner.invoke(app, ["check", "--rows", str(path), "--docs", str(DOCS_FIXTURE)])
    body = result.stdout.split("PROBLEM:")[0]
    assert json.loads(body)["rows"] == 5


def test_the_fixture_corpus_is_valid():
    assert len(read_jsonl(DOCS_FIXTURE, Doc)) == 5
