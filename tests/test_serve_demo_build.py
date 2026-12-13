"""The built folder must be complete, aligned and free of URLs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import typer
from typer.testing import CliRunner

from hinglish_search.schema import doc_to_text, write_jsonl
from hinglish_search.serve import demo_build as build_module
from hinglish_search.serve.demo_build import build_demo, display_row
from hinglish_search.serve.encoder import MODEL_NAME, OnnxEncoder
from test_serve_helpers import make_doc, make_source, write_word_model

INCOME_TAX_URL = "https://www.incometax.gov.in/iec/foportal/help/refund-faq"


@pytest.fixture
def inputs(tmp_path: Path) -> dict:
    docs = [
        make_doc("z-flight", "flight cancel", source_id="dgca", title="pension"),
        make_doc(
            "a-refund",
            "refund kab",
            source_id="income_tax",
            domain="tax",
            url=INCOME_TAX_URL,
            retrieved_on=None,
        ),
    ]
    sources = [make_source("dgca", "DGCA"), make_source("income_tax", "Income Tax Department")]
    docs_path, sources_path = tmp_path / "docs.jsonl", tmp_path / "sources.jsonl"
    write_jsonl(docs_path, docs)
    write_jsonl(sources_path, sources)
    exports = {
        "model": write_word_model(tmp_path / "model"),
        "baseline": write_word_model(tmp_path / "baseline"),
    }
    return {"docs": docs, "docs_path": docs_path, "sources_path": sources_path, "exports": exports}


def build(tmp_path: Path, inputs: dict) -> Path:
    out_dir = tmp_path / "space"
    build_demo(out_dir, inputs["exports"], inputs["docs_path"], inputs["sources_path"])
    return out_dir


def read_rows(out_dir: Path) -> list[dict]:
    lines = (out_dir / "data" / "docs.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_the_folder_holds_everything_a_space_needs(tmp_path: Path, inputs: dict) -> None:
    out_dir = build(tmp_path, inputs)
    for name in ("app.py", "README.md", "requirements.txt", "config.json"):
        assert (out_dir / name).exists()
    assert (out_dir / "hinglish_search" / "serve" / "encoder.py").exists()
    assert (out_dir / "hinglish_search" / "__init__.py").exists()
    assert (out_dir / "data" / "sources.json").exists()
    for panel in ("model", "baseline"):
        for name in ("model.onnx", "tokenizer.json", "manifest.json", "embeddings.npy"):
            assert (out_dir / "data" / panel / name).exists()


def test_the_copied_package_keeps_telemetry_off(tmp_path: Path, inputs: dict) -> None:
    """A Space imports this copy, so the setting has to travel with it."""
    copied = build(tmp_path, inputs) / "hinglish_search" / "serve" / "__init__.py"
    assert 'setdefault("ORT_DISABLE_TELEMETRY", "1")' in copied.read_text(encoding="utf-8")


def test_no_url_reaches_the_folder(tmp_path: Path, inputs: dict) -> None:
    """Income Tax restricts deep linking, and a shipped URL could be published by accident."""
    out_dir = build(tmp_path, inputs)
    written = (out_dir / "data" / "docs.jsonl").read_text(encoding="utf-8")
    written += (out_dir / "data" / "sources.json").read_text(encoding="utf-8")
    assert "http" not in written
    assert "url" not in read_rows(out_dir)[0]


def test_display_row_has_no_url_field() -> None:
    doc = make_doc("a", "refund kab", url=INCOME_TAX_URL)
    assert not any("url" in key for key in display_row(doc, make_source("dgca", "DGCA")))


def test_every_row_names_its_source_and_snapshot_date(tmp_path: Path, inputs: dict) -> None:
    rows = {row["doc_id"]: row for row in read_rows(build(tmp_path, inputs))}
    assert rows["z-flight"]["source_name"] == "DGCA"
    assert rows["z-flight"]["snapshot_date"] == "2026-10-01"


def test_a_document_without_a_date_takes_the_source_date(tmp_path: Path, inputs: dict) -> None:
    rows = {row["doc_id"]: row for row in read_rows(build(tmp_path, inputs))}
    assert rows["a-refund"]["snapshot_date"] == "2026-09-15"


def test_document_text_stays_verbatim(tmp_path: Path, inputs: dict) -> None:
    rows = {row["doc_id"]: row for row in read_rows(build(tmp_path, inputs))}
    assert rows["z-flight"]["text"] == "flight cancel"


def test_embeddings_line_up_with_the_written_documents(tmp_path: Path, inputs: dict) -> None:
    """A row out of step would attach every score to the wrong document."""
    out_dir = build(tmp_path, inputs)
    panel = out_dir / "data" / "model"
    vectors = np.load(panel / "embeddings.npy")
    rows = read_rows(out_dir)
    assert [row["doc_id"] for row in rows] == ["a-refund", "z-flight"]

    by_id = {doc.doc_id: doc for doc in inputs["docs"]}
    expected = OnnxEncoder(panel, threads=1).encode_documents(
        [doc_to_text(by_id[row["doc_id"]]) for row in rows]
    )
    assert vectors == pytest.approx(expected)
    assert vectors.dtype == np.float32


def test_a_panel_without_an_export_fails(tmp_path: Path, inputs: dict) -> None:
    exports = {"model": inputs["exports"]["model"]}
    with pytest.raises(ValueError, match="panels"):
        build_demo(tmp_path / "space", exports, inputs["docs_path"], inputs["sources_path"])


def test_an_export_with_changed_bytes_is_refused(tmp_path: Path, inputs: dict) -> None:
    path = inputs["exports"]["model"] / MODEL_NAME
    path.write_bytes(path.read_bytes()[:-1] + b"\x00")
    with pytest.raises(ValueError, match="does not match"):
        build(tmp_path, inputs)


def test_a_document_with_no_licence_record_is_refused(tmp_path: Path, inputs: dict) -> None:
    write_jsonl(inputs["sources_path"], [make_source("dgca", "DGCA")])
    with pytest.raises(ValueError, match="no licence record"):
        build(tmp_path, inputs)


def test_an_empty_corpus_is_refused(tmp_path: Path, inputs: dict) -> None:
    write_jsonl(inputs["docs_path"], [])
    with pytest.raises(ValueError, match="no documents"):
        build(tmp_path, inputs)


def test_the_command_line_takes_one_panel_flag_each(tmp_path: Path, inputs: dict) -> None:
    app = typer.Typer()
    app.command()(build_module.main)
    arguments = [
        str(tmp_path / "space"),
        "--panel",
        f"model={inputs['exports']['model']}",
        "--panel",
        f"baseline={inputs['exports']['baseline']}",
        "--docs",
        str(inputs["docs_path"]),
        "--sources",
        str(inputs["sources_path"]),
    ]
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output
    assert (tmp_path / "space" / "data" / "baseline" / "embeddings.npy").exists()
