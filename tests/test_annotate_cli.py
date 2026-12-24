import json
import re
import runpy

import pytest
from typer.testing import CliRunner

from hinglish_search.annotate import cli
from hinglish_search.annotate.cli import HOST, app
from hinglish_search.annotate.coverage import TOKEN_PAIRS
from hinglish_search.annotate.judging import save_judgment
from hinglish_search.annotate.store import POOL_NAME, Store
from hinglish_search.paths import ROOT
from hinglish_search.schema import Query, write_jsonl
from hinglish_search.testset import MANIFEST_NAME
from test_annotate_support import FakeRetriever, judging_set, make_doc, write_queries

runner = CliRunner()


def data_dir(store: Store) -> list[str]:
    return ["--data-dir", str(store.directory)]


def test_the_app_binds_to_this_machine_only(tmp_path, monkeypatch):
    calls = {}
    monkeypatch.setattr(cli.uvicorn, "run", lambda app, **kwargs: calls.update(kwargs))
    result = runner.invoke(app, ["serve", "--data-dir", str(tmp_path), "--port", "9001"])
    assert result.exit_code == 0
    assert calls["host"] == HOST == "127.0.0.1"
    assert calls["port"] == 9001


def test_there_is_no_option_to_bind_anywhere_else(tmp_path):
    result = runner.invoke(app, ["serve", "--host", "0.0.0.0", "--data-dir", str(tmp_path)])
    assert result.exit_code != 0
    assert "--host" not in runner.invoke(app, ["serve", "--help"]).output


def test_import_prints_what_happened(tmp_path):
    store = Store(tmp_path / "set")
    path = tmp_path / "form.csv"
    path.write_text("query,writer,grant\nmera paisa,chai,yes\nmera paisa,chai,yes\n", "utf-8")
    result = runner.invoke(app, ["import-csv", str(path), *data_dir(store)])
    assert result.exit_code == 0
    assert "Added 1, already in the set 1" in result.output


def test_import_can_be_told_the_grants_are_held(tmp_path):
    store = Store(tmp_path / "set")
    path = tmp_path / "form.csv"
    path.write_text("query,writer\nmera paisa,chai\n", "utf-8")
    assert "rejected 1" in runner.invoke(app, ["import-csv", str(path), *data_dir(store)]).output
    runner.invoke(app, ["import-csv", str(path), *data_dir(store), "--grants-held"])
    assert len(store.queries()) == 1


def test_a_bad_csv_is_a_clean_refusal(tmp_path):
    path = tmp_path / "form.csv"
    path.write_text("a,b\n1,2\n", "utf-8")
    result = runner.invoke(app, ["import-csv", str(path), "--data-dir", str(tmp_path / "set")])
    assert result.exit_code == 1
    assert "Refused" in result.output


def test_freezing_refuses_a_writer_without_a_grant(tmp_path):
    store = Store(tmp_path)
    store.append(
        "queries.jsonl", Query(query_id="q1", text="x", provenance="human", author="ghost")
    )
    result = runner.invoke(app, ["freeze-queries", "v1.0", *data_dir(store)])
    assert result.exit_code == 1
    assert "ghost" in result.output
    assert not store.path(MANIFEST_NAME).exists()


def test_freezing_works_then_refuses_to_run_twice(tmp_path):
    store = Store(tmp_path)
    write_queries(store, {"chai": ["mera paisa"]})
    assert runner.invoke(app, ["freeze-queries", "v1.0", *data_dir(store)]).exit_code == 0
    assert store.stage() == "queries_frozen"
    again = runner.invoke(app, ["freeze-queries", "v1.1", *data_dir(store)])
    assert again.exit_code == 1
    assert store.manifest()["version"] == "v1.0"


def test_freezing_an_empty_folder_is_a_clean_refusal(tmp_path):
    result = runner.invoke(app, ["freeze-queries", "v1.0", "--data-dir", str(tmp_path)])
    assert result.exit_code == 1
    assert "Refused" in result.output


def test_pooling_before_the_freeze_is_refused_without_loading_a_model(tmp_path, monkeypatch):
    def must_not_run(names):
        raise AssertionError("a model was loaded")
        yield  # pragma: no cover

    monkeypatch.setattr(cli, "configured_retrievers", must_not_run)
    store = Store(tmp_path / "set")
    docs_path = tmp_path / "docs.jsonl"
    write_jsonl(docs_path, [make_doc("d1")])
    write_queries(store, {"chai": ["mera paisa"]})

    result = runner.invoke(app, ["pool", *data_dir(store), "--docs", str(docs_path)])
    assert result.exit_code == 1
    assert "not frozen" in result.output
    assert not store.path(POOL_NAME).exists()


def test_pooling_uses_the_named_retrievers(tmp_path, monkeypatch):
    seen = []

    def fake_retrievers(names):
        seen.extend(names)
        yield FakeRetriever("one", {"mera paisa": ["d1"]})

    monkeypatch.setattr(cli, "configured_retrievers", fake_retrievers)
    store = Store(tmp_path / "set")
    docs_path = tmp_path / "docs.jsonl"
    write_jsonl(docs_path, [make_doc("d1")])
    write_queries(store, {"chai": ["mera paisa"]})
    runner.invoke(app, ["freeze-queries", "v1.0", *data_dir(store)])

    command = ["pool", *data_dir(store), "--docs", str(docs_path), "--retriever", "bm25-char"]
    result = runner.invoke(app, command)
    assert result.exit_code == 0, result.output
    assert seen == ["bm25-char"]
    assert "Pooled 1 pairs for 1 queries" in result.output


def test_pooling_defaults_to_the_agreed_five(tmp_path, monkeypatch):
    seen = []

    def fake_retrievers(names):
        seen.extend(names)
        return iter(())

    monkeypatch.setattr(cli, "configured_retrievers", fake_retrievers)
    store = Store(tmp_path / "set")
    docs_path = tmp_path / "docs.jsonl"
    write_jsonl(docs_path, [make_doc("d1")])
    write_queries(store, {"chai": ["mera paisa"]})
    runner.invoke(app, ["freeze-queries", "v1.0", *data_dir(store)])

    runner.invoke(app, ["pool", *data_dir(store), "--docs", str(docs_path)])
    assert seen == list(cli.DEFAULT_RETRIEVERS)


def test_coverage_prints_text_or_json(tmp_path):
    store = Store(tmp_path / "set")
    write_queries(store, {"chai": ["mera paisa"]})
    options = [*data_dir(store), "--docs", str(tmp_path / "docs.jsonl")]
    options += ["--reference", str(tmp_path / "none.json")]

    text = runner.invoke(app, ["coverage", *options])
    assert text.exit_code == 0
    assert "Stage: writing" in text.output

    as_json = runner.invoke(app, ["coverage", *options, "--json"])
    assert json.loads(as_json.output)["written"] == 1


def test_agreement_prints_the_kappa(tmp_path):
    built = judging_set(tmp_path, {"mera paisa": ["d1"]})
    query_id = built.store.queries()[0].query_id
    save_judgment(built.store, built.corpus, "anu", query_id, "d1", 2)
    save_judgment(built.store, built.corpus, "bala", query_id, "d1", 2, mode="second")
    result = runner.invoke(app, ["agreement", *data_dir(built.store)])
    assert result.exit_code == 0
    assert "1 shared judgments" in result.output


def test_freezing_judgments_refuses_an_unfinished_set(tmp_path):
    built = judging_set(tmp_path, {"mera paisa": ["d1"]})
    result = runner.invoke(
        app, ["freeze-judgments", *data_dir(built.store), "--docs", str(built.docs_path)]
    )
    assert result.exit_code == 1
    assert built.store.stage() == "queries_frozen"


def test_freezing_judgments_finishes_a_done_set(tmp_path):
    built = judging_set(tmp_path, {"mera paisa": ["d1"]})
    query_id = built.store.queries()[0].query_id
    save_judgment(built.store, built.corpus, "anu", query_id, "d1", 2)
    result = runner.invoke(
        app, ["freeze-judgments", *data_dir(built.store), "--docs", str(built.docs_path)]
    )
    assert result.exit_code == 0, result.output
    assert built.store.stage() == "judgments_frozen"


def test_python_dash_m_runs_the_commands(monkeypatch):
    monkeypatch.setattr("sys.argv", ["annotate", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("hinglish_search.annotate", run_name="__main__")
    assert exit_info.value.code == 0


def test_the_guide_primes_nobody_and_keeps_its_promises():
    guide = (ROOT / "docs" / "TEST_SET_GUIDE.md").read_text(encoding="utf-8")
    words = set(re.findall(r"[a-z]+", guide.casefold()))
    assert not words & {form for pair in TOKEN_PAIRS for form in pair}
    assert "CC BY 4.0" in guide
    assert "18 hours" in guide
    for command in app.registered_commands:
        name = command.name or command.callback.__name__
        assert name in guide, name
