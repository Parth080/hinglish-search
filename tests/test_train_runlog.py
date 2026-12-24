"""The run log is append-only, readable and tied to the exact data."""

from __future__ import annotations

import hashlib
import json

import pytest

from hinglish_search.train.runlog import append_run, run_record, sha256_file


@pytest.fixture
def data_files(tmp_path):
    rows, docs = tmp_path / "rows.jsonl", tmp_path / "docs.jsonl"
    rows.write_text("rows v1\n", encoding="utf-8")
    docs.write_text("docs v1\n", encoding="utf-8")
    return rows, docs


def strict_loads(line: str) -> dict:
    def refuse(token: str):
        raise ValueError(f"not strict JSON: {token}")

    return json.loads(line, parse_constant=refuse)


def lines_in(directory) -> list[str]:
    return (directory / "log.jsonl").read_text(encoding="utf-8").splitlines()


def record(data_files, **changes) -> dict:
    settings = {"run_name": "run", "config": {"seed": 13}, "metrics": {"mrr": 0.5}} | changes
    return run_record(
        settings["run_name"],
        settings["config"],
        *data_files,
        settings["metrics"],
        settings.get("error"),
    )


def test_a_record_holds_the_config_the_hashes_and_the_metrics(data_files):
    entry = record(data_files)
    assert entry["config"] == {"seed": 13}
    assert entry["metrics"] == {"mrr": 0.5}
    assert entry["train_rows_sha256"] == hashlib.sha256(b"rows v1\n").hexdigest()
    assert entry["corpus_sha256"] == hashlib.sha256(b"docs v1\n").hexdigest()
    assert entry["status"] == "ok"
    assert entry["error"] is None


def test_the_hashes_follow_the_data_not_the_filename(data_files):
    before = record(data_files)
    data_files[1].write_text("docs revised\n", encoding="utf-8")
    after = record(data_files)
    assert after["corpus_sha256"] != before["corpus_sha256"]
    assert after["train_rows_sha256"] == before["train_rows_sha256"]


def test_a_failed_run_says_so(data_files):
    entry = record(data_files, metrics=None, error="NanEmbeddingError('step 5')")
    assert entry["status"] == "failed"
    assert entry["error"] == "NanEmbeddingError('step 5')"
    assert entry["metrics"] == {}


def test_library_versions_are_recorded(data_files):
    versions = record(data_files)["versions"]
    assert set(versions) == {"torch", "transformers", "sentence-transformers", "python"}


def test_each_run_adds_exactly_one_line(tmp_path, data_files):
    append_run(record(data_files, run_name="first"), tmp_path)
    append_run(record(data_files, run_name="second"), tmp_path)
    names = [json.loads(line)["run_name"] for line in lines_in(tmp_path)]
    assert names == ["first", "second"]


def test_older_lines_are_never_rewritten(tmp_path, data_files):
    append_run(record(data_files, run_name="first"), tmp_path)
    first = lines_in(tmp_path)[0]
    append_run(record(data_files, run_name="second"), tmp_path)
    assert lines_in(tmp_path)[0] == first


def test_the_log_folder_is_created_when_missing(tmp_path, data_files):
    path = append_run(record(data_files), tmp_path / "new" / "runs")
    assert path == tmp_path / "new" / "runs" / "log.jsonl"
    assert path.exists()


def test_a_nan_metric_cannot_corrupt_the_log(tmp_path, data_files):
    metrics = {"mrr": float("nan"), "nested": {"ndcg": float("inf")}, "values": [float("nan"), 1.0]}
    append_run(record(data_files, metrics=metrics), tmp_path)
    logged = strict_loads(lines_in(tmp_path)[0])
    assert logged["metrics"] == {"mrr": None, "nested": {"ndcg": None}, "values": [None, 1.0]}


def test_hindi_text_stays_readable(tmp_path, data_files):
    append_run(record(data_files, config={"note": "हिंदी"}), tmp_path)
    assert "हिंदी" in lines_in(tmp_path)[0]


def test_file_hash_reads_the_bytes(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"\x00\xff")
    assert sha256_file(path) == hashlib.sha256(b"\x00\xff").hexdigest()
