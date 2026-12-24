import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from hinglish_search import cli
from hinglish_search.annotate.cli import app as annotate_app
from hinglish_search.annotate.store import Store
from hinglish_search.cli import app
from hinglish_search.corpus.fetch import FetchError
from hinglish_search.corpus.sources import SourceAdapter, dgca, discover_adapters
from hinglish_search.gen import __main__ as generator
from hinglish_search.gen.ollama import OllamaUnavailable
from hinglish_search.paths import DOCS_PATH, MODELS, ROOT, TESTSET_DIR
from hinglish_search.schema import Doc, Source, read_jsonl, write_jsonl
from hinglish_search.testset import MANIFEST_NAME, Gate
from test_annotate_support import write_queries

TINY = Path(__file__).parent / "fixtures" / "eval" / "tiny"
runner = CliRunner()


def invoke(*args: object, **kwargs: object):
    return runner.invoke(app, [str(arg) for arg in args], **kwargs)


def command_paths(command: object, prefix: tuple[str, ...] = ()) -> set[str]:
    paths: set[str] = set()
    for name, child in getattr(command, "commands", {}).items():
        path = (*prefix, name)
        paths.add(" ".join(path))
        paths |= command_paths(child, path)
    return paths


def corpus_doc(source: str, number: int, retrieved_on: str = "2026-10-01") -> Doc:
    return Doc(
        doc_id=f"{source}-{number}",
        source_id=source,
        domain=source,
        lang="en",
        title=f"Question {number} on {source}",
        text=f"Answer {number} on {source}, long enough to survive the build step's stub rule.",
        url=f"https://example.gov.in/{source}/{number}",
        retrieved_on=retrieved_on,
    )


def write_raw(corpus_dir: Path, source: str, retrieved_on: str = "2026-10-01") -> None:
    docs = [corpus_doc(source, number, retrieved_on) for number in range(5)]
    write_jsonl(corpus_dir / "raw" / f"{source}.jsonl", docs)


class FakeAdapter(SourceAdapter):
    """Yields a set list of documents, or raises partway through."""

    def __init__(
        self,
        source_id: str,
        enabled: bool = True,
        requires_env: tuple[str, ...] = (),
        docs: tuple[str, ...] = ("one", "two"),
        error: Exception | None = None,
    ) -> None:
        self.source = dgca.ADAPTER.source.model_copy(update={"source_id": source_id})
        self.enabled_by_default = enabled
        self.requires_env = requires_env
        self.docs = docs
        self.error = error
        self.ran = False

    def collect(self, client):
        self.ran = True
        for number, _ in enumerate(self.docs):
            yield corpus_doc(self.source.source_id, number)
        if self.error:
            raise self.error


@pytest.fixture
def adapters(monkeypatch: pytest.MonkeyPatch):
    def install(*fakes: FakeAdapter) -> None:
        found = {fake.source.source_id: fake for fake in fakes}
        monkeypatch.setattr("hinglish_search.corpus.sources.discover_adapters", lambda: found)

    return install


def test_every_planned_command_exists():
    expected = {
        "corpus fetch",
        "corpus build",
        "testset coverage",
        "testset freeze-queries",
        "testset pool",
        "testset freeze-judgments",
        "testset gate",
        "annotate",
        "eval run",
        "eval baselines",
        "eval report",
        "gen estimate",
        "gen run",
        "gen clean",
        "gen check",
        "train prepare",
        "train run",
        "train regression",
        "serve export",
        "serve verify",
        "serve latency",
        "demo",
        "proxy fetch",
    }
    assert expected <= command_paths(typer.main.get_command(app))


def test_the_app_is_named_hs_and_pyproject_points_at_it():
    assert app.info.name == "hs"
    assert 'hs = "hinglish_search.cli:app"' in (ROOT / "pyproject.toml").read_text("utf-8")


def test_importing_the_cli_needs_no_optional_extra():
    code = (
        "import sys; import hinglish_search.cli; "
        "print(sorted({'torch', 'gradio', 'fastapi', 'matplotlib', 'onnxruntime'} & set(sys.modules)))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_the_cli_turns_ort_telemetry_off_before_anything_can_import_it():
    environment = {
        name: value for name, value in os.environ.items() if name != "ORT_DISABLE_TELEMETRY"
    }
    code = "import os, hinglish_search.cli; print(os.environ['ORT_DISABLE_TELEMETRY'])"
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=environment
    )
    assert done.stdout.strip() == "1"


@pytest.mark.parametrize(
    "command",
    [
        ("testset", "coverage"),
        ("testset", "pool"),
        ("testset", "freeze-judgments"),
        ("gen", "estimate"),
        ("gen", "check"),
        ("train", "prepare"),
        ("train", "run"),
        ("serve", "export"),
        ("serve", "verify"),
        ("serve", "latency"),
        ("annotate",),
    ],
)
def test_a_forwarded_command_shows_the_modules_own_help(command):
    result = invoke(*command, "--help")
    assert result.exit_code == 0, result.output
    assert "Usage:" in result.output


def test_serve_verify_really_reaches_the_module(monkeypatch):
    seen: list[tuple] = []
    monkeypatch.setattr(
        "hinglish_search.serve.verify.verify_quantization",
        lambda *args: seen.append(args) or {"passed": False},
    )
    monkeypatch.setattr("hinglish_search.serve.verify.get_spec", lambda name: {"name": name})
    result = invoke("serve", "verify", "export", "embeddinggemma-2", "set", "--tolerance", "0.02")
    assert result.exit_code == 1
    assert seen == [(Path("export"), {"name": "embeddinggemma-2"}, Path("set"), 0.02)]


def test_fetch_skips_a_disabled_source_and_says_so(adapters, tmp_path):
    fake = FakeAdapter("off", enabled=False)
    adapters(fake)
    result = invoke("corpus", "fetch", "--corpus-dir", tmp_path)
    assert result.exit_code == 0, result.output
    assert "Skipped off: disabled by default" in result.output
    assert not fake.ran
    assert not (tmp_path / "raw" / "off.jsonl").exists()


def test_fetch_skips_a_source_missing_its_key_and_names_the_key(adapters, tmp_path, monkeypatch):
    monkeypatch.delenv("SOME_KEY", raising=False)
    fake = FakeAdapter("keyed", requires_env=("SOME_KEY",))
    adapters(fake)
    result = invoke("corpus", "fetch", "--corpus-dir", tmp_path)
    assert result.exit_code == 0, result.output
    assert "Skipped keyed: needs SOME_KEY" in result.output
    assert not fake.ran


def test_an_empty_key_counts_as_missing(adapters, tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_KEY", "")
    fake = FakeAdapter("keyed", requires_env=("SOME_KEY",))
    adapters(fake)
    invoke("corpus", "fetch", "--corpus-dir", tmp_path)
    assert not fake.ran


def test_fetch_writes_one_raw_file_per_source(adapters, tmp_path):
    adapters(FakeAdapter("first"), FakeAdapter("second", docs=("one",)))
    result = invoke("corpus", "fetch", "--corpus-dir", tmp_path)
    assert result.exit_code == 0, result.output
    assert len(read_jsonl(tmp_path / "raw" / "first.jsonl", Doc)) == 2
    assert len(read_jsonl(tmp_path / "raw" / "second.jsonl", Doc)) == 1
    assert "first: 2 documents." in result.output


def test_source_limits_the_fetch(adapters, tmp_path):
    first, second = FakeAdapter("first"), FakeAdapter("second")
    adapters(first, second)
    invoke("corpus", "fetch", "--source", "second", "--corpus-dir", tmp_path)
    assert second.ran and not first.ran


def test_naming_a_disabled_source_turns_it_on(adapters, tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_KEY", "secret")
    fake = FakeAdapter("off", enabled=False, requires_env=("SOME_KEY",))
    adapters(fake)
    invoke("corpus", "fetch", "--source", "off", "--corpus-dir", tmp_path)
    assert fake.ran


def test_naming_a_source_does_not_waive_its_key(adapters, tmp_path, monkeypatch):
    monkeypatch.delenv("SOME_KEY", raising=False)
    fake = FakeAdapter("off", enabled=False, requires_env=("SOME_KEY",))
    adapters(fake)
    result = invoke("corpus", "fetch", "--source", "off", "--corpus-dir", tmp_path)
    assert "Skipped off: needs SOME_KEY" in result.output
    assert not fake.ran


def test_an_unknown_source_is_refused_before_any_fetch(adapters, tmp_path):
    fake = FakeAdapter("real")
    adapters(fake)
    result = invoke("corpus", "fetch", "--source", "typo", "--corpus-dir", tmp_path)
    assert result.exit_code != 0
    assert not fake.ran


@pytest.mark.parametrize(
    "error", [FetchError("down"), PermissionError("robots"), ValueError("layout")]
)
def test_a_failure_keeps_the_old_raw_file_and_the_other_sources_still_run(
    adapters, tmp_path, error
):
    write_raw(tmp_path, "broken")
    before = (tmp_path / "raw" / "broken.jsonl").read_bytes()
    healthy = FakeAdapter("healthy")
    adapters(FakeAdapter("broken", error=error), healthy)

    result = invoke("corpus", "fetch", "--corpus-dir", tmp_path)
    assert result.exit_code == 1
    assert "Failed broken" in result.output
    assert (tmp_path / "raw" / "broken.jsonl").read_bytes() == before
    assert healthy.ran


def test_a_source_that_collects_nothing_keeps_the_old_raw_file(adapters, tmp_path):
    write_raw(tmp_path, "emptied")
    before = (tmp_path / "raw" / "emptied.jsonl").read_bytes()
    adapters(FakeAdapter("emptied", docs=()))
    result = invoke("corpus", "fetch", "--corpus-dir", tmp_path)
    assert result.exit_code == 1
    assert (tmp_path / "raw" / "emptied.jsonl").read_bytes() == before


@pytest.fixture
def corpus_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "corpus"
    for source in ("dgca", "cpgrams"):
        write_raw(folder, source)
    return folder


def test_build_writes_the_corpus_and_a_licence_record_for_each_source(corpus_dir):
    result = invoke("corpus", "build", "--corpus-dir", corpus_dir)
    assert result.exit_code == 0, result.output

    docs = read_jsonl(corpus_dir / "docs.jsonl", Doc)
    assert {doc.source_id for doc in docs} == {"dgca", "cpgrams"}
    assert all(doc.split and doc.group_id for doc in docs)

    records = {row.source_id: row for row in read_jsonl(corpus_dir / "sources.jsonl", Source)}
    adapters = discover_adapters()
    assert set(records) == {"dgca", "cpgrams"}
    assert records["dgca"].license_quote == adapters["dgca"].source.license_quote
    assert records["cpgrams"].attribution == adapters["cpgrams"].source.attribution

    assert json.loads((corpus_dir / "build_report.json").read_text("utf-8"))["documents"] == 10
    assert json.loads(result.output)["by_source"] == {"cpgrams": 5, "dgca": 5}


def test_build_holds_out_dgca_by_default(corpus_dir):
    invoke("corpus", "build", "--corpus-dir", corpus_dir)
    docs = read_jsonl(corpus_dir / "docs.jsonl", Doc)
    assert {doc.split for doc in docs if doc.source_id == "dgca"} == {"heldout_source"}
    assert "heldout_source" not in {doc.split for doc in docs if doc.source_id == "cpgrams"}


def test_build_can_hold_out_another_source(corpus_dir):
    invoke("corpus", "build", "--heldout", "cpgrams", "--corpus-dir", corpus_dir)
    docs = read_jsonl(corpus_dir / "docs.jsonl", Doc)
    assert {doc.split for doc in docs if doc.source_id == "cpgrams"} == {"heldout_source"}
    assert "heldout_source" not in {doc.split for doc in docs if doc.source_id == "dgca"}


def test_kcc_stays_out_of_training_even_if_nobody_asks(corpus_dir):
    write_raw(corpus_dir, "kcc")
    assert invoke("corpus", "build", "--corpus-dir", corpus_dir).exit_code == 0
    docs = read_jsonl(corpus_dir / "docs.jsonl", Doc)
    assert {doc.split for doc in docs if doc.source_id == "kcc"} == {"heldout_source"}


def test_build_refuses_when_the_heldout_source_has_no_raw_file(tmp_path):
    write_raw(tmp_path, "cpgrams")
    result = invoke("corpus", "build", "--corpus-dir", tmp_path)
    assert result.exit_code == 1
    assert "Refused" in result.output and "dgca" in result.output
    assert not (tmp_path / "docs.jsonl").exists()
    assert not (tmp_path / "sources.jsonl").exists()


def test_build_refuses_with_no_raw_files_and_says_what_to_do(tmp_path):
    (tmp_path / "raw").mkdir()
    result = invoke("corpus", "build", "--corpus-dir", tmp_path)
    assert result.exit_code == 1
    assert "hs corpus fetch" in result.output


def test_a_raw_file_with_no_adapter_never_joins_the_corpus(corpus_dir):
    write_raw(corpus_dir, "stray")
    result = invoke("corpus", "build", "--corpus-dir", corpus_dir)
    assert result.exit_code == 0, result.output
    assert "Skipped stray: no adapter" in result.output
    assert "stray" not in {doc.source_id for doc in read_jsonl(corpus_dir / "docs.jsonl", Doc)}


def test_a_source_record_is_dated_by_its_raw_file_not_by_the_adapter(tmp_path):
    write_raw(tmp_path, "dgca", retrieved_on="2031-02-03")
    invoke("corpus", "build", "--corpus-dir", tmp_path)
    assert read_jsonl(tmp_path / "sources.jsonl", Source)[0].retrieved_on == "2031-02-03"


def test_build_leaves_no_working_files(corpus_dir):
    invoke("corpus", "build", "--corpus-dir", corpus_dir)
    assert sorted(path.name for path in corpus_dir.iterdir()) == [
        "build_report.json",
        "docs.jsonl",
        "raw",
        "sources.jsonl",
    ]


def test_building_twice_gives_the_same_bytes(corpus_dir):
    invoke("corpus", "build", "--corpus-dir", corpus_dir)
    first = (corpus_dir / "docs.jsonl").read_bytes()
    invoke("corpus", "build", "--corpus-dir", corpus_dir)
    assert (corpus_dir / "docs.jsonl").read_bytes() == first


@pytest.fixture
def pinned(corpus_dir: Path) -> Path:
    """A built corpus and a test set pooled on an older one."""
    assert invoke("corpus", "build", "--corpus-dir", corpus_dir).exit_code == 0
    testset = corpus_dir.parent / "testset"
    testset.mkdir()
    (testset / "pool_meta.json").write_text(json.dumps({"corpus_sha256": "older"}), "utf-8")
    return testset


def test_a_changed_corpus_is_refused_once_the_test_set_is_pooled(corpus_dir, pinned):
    before = {
        name: (corpus_dir / name).read_bytes()
        for name in ("docs.jsonl", "sources.jsonl", "build_report.json")
    }
    write_raw(corpus_dir, "rbi_fame")
    result = invoke("corpus", "build", "--corpus-dir", corpus_dir)
    assert result.exit_code == 1
    assert "pool_meta.json" in result.output
    for name, content in before.items():
        assert (corpus_dir / name).read_bytes() == content


def test_a_frozen_manifest_pins_the_corpus_too(corpus_dir, pinned):
    (pinned / "pool_meta.json").unlink()
    (pinned / MANIFEST_NAME).write_text(json.dumps({"corpus_sha256": "older"}), "utf-8")
    assert invoke("corpus", "build", "--corpus-dir", corpus_dir).exit_code == 1


def test_a_manifest_from_before_judging_pins_nothing(corpus_dir, pinned):
    (pinned / "pool_meta.json").unlink()
    (pinned / MANIFEST_NAME).write_text(json.dumps({"stage": "queries_frozen"}), "utf-8")
    assert invoke("corpus", "build", "--corpus-dir", corpus_dir).exit_code == 0


def test_a_rebuild_with_the_same_bytes_passes_the_pin(corpus_dir, pinned):
    digest = cli.hashlib.sha256((corpus_dir / "docs.jsonl").read_bytes()).hexdigest()
    (pinned / "pool_meta.json").write_text(json.dumps({"corpus_sha256": digest}), "utf-8")
    assert invoke("corpus", "build", "--corpus-dir", corpus_dir).exit_code == 0


def test_force_replaces_a_pinned_corpus(corpus_dir, pinned):
    write_raw(corpus_dir, "rbi_fame")
    result = invoke("corpus", "build", "--force", "--corpus-dir", corpus_dir)
    assert result.exit_code == 0, result.output
    assert "rbi_fame" in {doc.source_id for doc in read_jsonl(corpus_dir / "docs.jsonl", Doc)}


def test_a_build_over_the_ceiling_says_so_and_keeps_every_document(corpus_dir, monkeypatch):
    monkeypatch.setattr(cli, "MAX_DOCUMENTS", 9)
    result = invoke("corpus", "build", "--corpus-dir", corpus_dir)
    assert result.exit_code == 0, result.output
    assert "Over the plan: 10 documents" in result.output
    assert len(read_jsonl(corpus_dir / "docs.jsonl", Doc)) == 10


def test_a_set_is_found_by_name_or_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "PROXY_DIR", tmp_path)
    (tmp_path / "patle").mkdir()
    assert cli._set_dir("testset") == TESTSET_DIR
    assert cli._set_dir("patle") == tmp_path / "patle"
    assert cli._set_dir(str(TINY)) == TINY
    with pytest.raises(typer.BadParameter):
        cli._set_dir("no-such-set")


def test_gate_stamps_an_llm_set_and_exits_1():
    result = invoke("testset", "gate", "--set", TINY)
    assert result.exit_code == 1
    assert result.output.startswith("NOT A BENCHMARK RESULT")
    assert "not written by people (llm-pilot)" in result.output


def test_gate_on_an_empty_folder_is_a_refusal_not_a_crash(tmp_path):
    result = invoke("testset", "gate", "--set", tmp_path)
    assert result.exit_code == 1
    assert "no query set" in result.output


def test_gate_passes_only_when_the_gate_says_so(monkeypatch):
    seen: list[tuple] = []

    def passing(set_dir: Path, docs_path: Path) -> Gate:
        seen.append((set_dir, docs_path))
        return Gate(True)

    monkeypatch.setattr("hinglish_search.testset.check_gate", passing)
    result = invoke("testset", "gate")
    assert result.exit_code == 0
    assert result.output.strip() == "Frozen human-written benchmark."
    assert seen == [(TESTSET_DIR, DOCS_PATH)]


def test_gate_reads_a_sets_own_documents(monkeypatch):
    seen: list[Path] = []
    monkeypatch.setattr(
        "hinglish_search.testset.check_gate",
        lambda set_dir, docs_path: seen.append(docs_path) or Gate(True),
    )
    invoke("testset", "gate", "--set", TINY)
    assert seen == [TINY / "docs.jsonl"]


def test_freeze_queries_takes_the_version_as_an_option(tmp_path):
    store = Store(tmp_path / "set")
    write_queries(store, {"chai": ["mera paisa kab aayega"]})
    result = invoke("testset", "freeze-queries", "--version", "v1.0", "--data-dir", store.directory)
    assert result.exit_code == 0, result.output
    assert json.loads(store.path(MANIFEST_NAME).read_text("utf-8"))["version"] == "v1.0"


def test_freeze_queries_needs_a_version(tmp_path):
    assert invoke("testset", "freeze-queries", "--data-dir", tmp_path).exit_code != 0


def test_freeze_queries_keeps_the_grant_rule(tmp_path):
    store = Store(tmp_path / "set")
    write_queries(store, {"chai": ["mera paisa kab aayega"]})
    store.path("grants.jsonl").unlink()
    result = invoke("testset", "freeze-queries", "--version", "v1.0", "--data-dir", store.directory)
    assert result.exit_code == 1
    assert "no CC BY 4.0 grant" in result.output
    assert not store.path(MANIFEST_NAME).exists()


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (["testset", "pool", "--retriever", "bm25-char"], ["pool", "--retriever", "bm25-char"]),
        (["testset", "coverage", "--json"], ["coverage", "--json"]),
        (["testset", "freeze-judgments"], ["freeze-judgments"]),
        (["annotate"], ["serve"]),
        (["annotate", "import-csv", "form.csv"], ["import-csv", "form.csv"]),
    ],
)
def test_test_set_commands_pass_their_arguments_through(monkeypatch, command, expected):
    seen: list[list[str]] = []
    monkeypatch.setattr(cli, "_annotate", seen.append)
    assert invoke(*command).exit_code == 0
    assert seen == [expected]


def test_eval_run_and_report_work_from_a_folder_and_a_split(tmp_path):
    result = invoke(
        "eval",
        "run",
        "--model",
        "bm25-word",
        "--model",
        "bm25-char",
        "--set",
        TINY,
        "--split",
        "test",
        "--results-dir",
        tmp_path,
    )
    assert result.exit_code == 0, result.output
    assert sorted(path.name for path in (tmp_path / "tiny-test").iterdir()) == [
        "bm25-char.json",
        "bm25-word.json",
    ]

    result = invoke("eval", "report", "--set", TINY, "--split", "test", "--results-dir", tmp_path)
    assert result.exit_code == 0, result.output
    report = (tmp_path / "tiny-test" / "REPORT.md").read_text("utf-8")
    assert report.startswith("# Not a benchmark")


def test_eval_run_needs_a_model_and_a_set():
    assert invoke("eval", "run", "--set", TINY).exit_code != 0
    assert invoke("eval", "run", "--model", "bm25-word").exit_code != 0


def test_eval_run_refuses_an_unknown_system(tmp_path):
    result = invoke("eval", "run", "--model", "typo", "--set", TINY, "--results-dir", tmp_path)
    assert result.exit_code == 1
    assert "no spec named typo" in result.output


def test_eval_run_on_a_set_with_no_queries_is_a_refusal(tmp_path):
    result = invoke(
        "eval", "run", "--model", "bm25-word", "--set", tmp_path, "--results-dir", tmp_path
    )
    assert result.exit_code == 1
    assert "Refused" in result.output


def test_eval_report_refuses_when_nothing_was_scored(tmp_path):
    result = invoke("eval", "report", "--set", "nothing", "--results-dir", tmp_path)
    assert result.exit_code == 1
    assert "no results" in result.output


def test_baselines_leave_out_trained_models_and_skip_what_cannot_run(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    specs = [
        {"name": "bm25-word", "kind": "bm25", "analyzer": "word", "open_weight": True},
        {
            "name": "ours",
            "kind": "bm25",
            "analyzer": "char",
            "open_weight": True,
            "baseline": False,
        },
        {"name": "api", "kind": "openai", "model": "m", "open_weight": False},
    ]
    monkeypatch.setattr("hinglish_search.eval.runner.load_specs", lambda: specs)
    result = invoke(
        "eval", "baselines", "--set", TINY, "--split", "test", "--results-dir", tmp_path
    )
    assert result.exit_code == 0, result.output
    assert [path.name for path in (tmp_path / "tiny-test").iterdir()] == ["bm25-word.json"]


def test_gen_run_generates_then_adds_noise_in_order(monkeypatch):
    calls: list[tuple] = []
    monkeypatch.setattr(generator, "fetch_xlit_command", lambda: calls.append(("xlit",)))
    monkeypatch.setattr(
        generator,
        "generate",
        lambda run, limit, model=None: calls.append(("generate", run, limit, model)),
    )
    monkeypatch.setattr(generator, "noise", lambda run: calls.append(("noise", run)))

    result = invoke("gen", "run", "--run", "r1", "--limit", "20", "--model", "m:1")
    assert result.exit_code == 0, result.output
    assert calls == [("xlit",), ("generate", "r1", 20, "m:1"), ("noise", "r1")]


def test_gen_run_stops_before_noise_if_ollama_is_down(monkeypatch):
    def down(*_args: object, **_kwargs: object) -> None:
        raise OllamaUnavailable("cannot reach Ollama")

    noised: list[str] = []
    monkeypatch.setattr(generator, "fetch_xlit_command", lambda: None)
    monkeypatch.setattr(generator, "generate", down)
    monkeypatch.setattr(generator, "noise", noised.append)

    result = invoke("gen", "run")
    assert result.exit_code == 1
    assert "cannot reach Ollama" in result.output
    assert not noised


def test_gen_clean_shows_the_leak_filters_refusal_in_one_line(monkeypatch):
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise ValueError("no query text found for ['testset']")

    monkeypatch.setattr(generator, "clean_run", refuse)
    result = invoke("gen", "clean", "--run", "r1")
    assert result.exit_code == 1
    assert result.output.strip() == "Refused: no query text found for ['testset']"


@pytest.mark.parametrize("command", ["estimate", "check"])
def test_gen_commands_pass_their_arguments_through(monkeypatch, command):
    seen: list[list[str]] = []
    monkeypatch.setattr(cli, "_gen", seen.append)
    assert invoke("gen", command, "--docs", "file").exit_code == 0
    assert seen == [[command, "--docs", "file"]]


def test_train_regression_compares_the_saved_model_with_its_base(monkeypatch, tmp_path):
    from hinglish_search.train import finetune

    loaded: list[str] = []
    seen: list[tuple] = []
    monkeypatch.setattr(finetune, "load_base_model", lambda spec, device: "base")
    monkeypatch.setattr(finetune, "pick_device", lambda requested: "cpu")
    monkeypatch.setattr(finetune, "english_evaluator", lambda *args: "evaluator")
    monkeypatch.setattr(finetune, "selection_sets", lambda *args: ["dev set"])

    def load_tuned(path: str, **_kwargs: object) -> str:
        loaded.append(path)
        return "tuned"

    def check(*args: object) -> dict:
        seen.append(args)
        return {"flagged": []}

    monkeypatch.setattr(finetune, "SentenceTransformer", load_tuned)
    monkeypatch.setattr(finetune, "check_regression", check)

    result = invoke("train", "regression", "--run", "my-run")
    assert result.exit_code == 0, result.output
    assert loaded == [str(MODELS / "my-run")]
    assert seen[0][:2] == ("base", "tuned")
    assert seen[0][3:5] == (["dev set"], "evaluator")
    assert json.loads(result.output) == {"flagged": []}


def test_demo_builds_when_given_panels_then_runs_the_built_app(tmp_path, monkeypatch):
    built: list[tuple] = []

    def build(folder: Path, panels: list[str]) -> None:
        built.append((folder, panels))
        (folder / "app.py").write_text("", "utf-8")

    ran: list[list[str]] = []
    monkeypatch.setattr("hinglish_search.serve.demo_build.main", build)
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda args, check: ran.append(args) or subprocess.CompletedProcess(args, 0),
    )
    result = invoke("demo", tmp_path, "--panel", "model=a", "--panel", "baseline=b")
    assert result.exit_code == 0, result.output
    assert built == [(tmp_path, ["model=a", "baseline=b"])]
    assert ran == [[sys.executable, str(tmp_path / "app.py")]]


def test_demo_with_no_built_folder_says_what_to_do(tmp_path):
    result = invoke("demo", tmp_path)
    assert result.exit_code == 1
    assert "--panel" in result.output


def test_proxy_fetch_calls_the_builder(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr("hinglish_search.proxy.__main__.main", lambda: calls.append("built"))
    assert invoke("proxy", "fetch").exit_code == 0
    assert calls == ["built"]


DOCS = ("HOW_TO_RUN.md", "ARCHITECTURE.md", "DECISIONS.md", "TEST_SET_GUIDE.md")
_MENTIONED = re.compile(r"(?:^|[\s`(/])hs ((?:[a-z][a-z-]*)(?: [a-z][a-z-]*)?)", re.MULTILINE)


def mentioned_commands(text: str) -> set[str]:
    return set(_MENTIONED.findall(text))


def test_every_command_the_docs_and_makefile_name_exists():
    known = command_paths(typer.main.get_command(app))
    known |= {f"annotate {path}" for path in command_paths(typer.main.get_command(annotate_app))}
    texts = [(ROOT / "docs" / name).read_text("utf-8") for name in DOCS]
    # The Makefile calls the command through a variable.
    texts.append((ROOT / "Makefile").read_text("utf-8").replace("$(HS)", "hs"))

    seen: set[str] = set()
    for text in texts:
        seen |= mentioned_commands(text)
    assert len(seen) > 15
    for mention in seen:
        group = mention.split()[0]
        assert (
            mention in known
            or group in known
            and group
            not in {
                "corpus",
                "testset",
                "eval",
                "gen",
                "train",
                "serve",
                "proxy",
            }
        ), mention


def make_lines(target: str) -> str:
    done = subprocess.run(
        ["make", "-n", target], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return done.stdout


@pytest.mark.skipif(shutil.which("make") is None, reason="make is not installed")
def test_rerun_covers_what_needs_nobody_and_stops_before_what_does():
    lines = make_lines("rerun")
    for step in ("corpus fetch", "corpus build", "proxy fetch", "eval baselines", "eval report"):
        assert step in lines
    for step in ("hs annotate", "freeze-queries", "freeze-judgments", "train run", "--split test"):
        assert step not in lines


@pytest.mark.skipif(shutil.which("make") is None, reason="make is not installed")
def test_rerun_scores_proxies_on_dev_only():
    baseline_lines = [line for line in make_lines("rerun").splitlines() if "eval baselines" in line]
    assert baseline_lines
    assert all("--split dev" in line for line in baseline_lines)


def test_gitignore_keeps_what_may_not_be_rehosted_out():
    lines = (ROOT / ".gitignore").read_text("utf-8").splitlines()
    for entry in ("/data/", "/models/", "/runs/", "/results/", ".env*", "/kaggle_upload/"):
        assert entry in lines


def test_training_notes_identify_generator_and_third_party_sources():
    notes = (ROOT / "docs" / "DECISIONS.md").read_text("utf-8")
    for phrase in ("Sarvam-M", "Xlit", "Gemma Prohibited Use Policy", "AI4Bharat"):
        assert phrase in notes
