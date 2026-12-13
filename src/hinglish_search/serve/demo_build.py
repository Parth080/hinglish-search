"""Build the folder the demo runs from.

Run ``python -m hinglish_search.serve.demo_build OUT_DIR --panel model=DIR --panel
baseline=DIR``, one ``--panel`` for each panel in ``demo/config.json``, with DIR a
folder written by ``export.py``.

The result is a complete Hugging Face Space: the app, its config, the document
text, precomputed document embeddings and the model files. Once built it needs no
torch and no network.

URLs are left out on purpose. Income Tax restricts deep linking and RBI's terms
require permission for internal links, and the other sources' linking terms have
not been read. A URL that is not in the folder cannot be published by accident.
The corpus keeps every URL for traceability.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from hinglish_search.paths import DOCS_PATH, ROOT, SOURCES_PATH
from hinglish_search.schema import Doc, Source, doc_to_text, read_jsonl
from hinglish_search.serve.encoder import (
    MANIFEST_NAME,
    MODEL_NAME,
    OnnxEncoder,
    check_files,
    read_manifest,
    sha256_of,
)

DEMO_SOURCE_DIR = ROOT / "demo"
PACKAGE_DIR = Path(__file__).resolve().parents[1]

CONFIG_NAME = "config.json"
DATA_DIR_NAME = "data"
DOCS_NAME = "docs.jsonl"
SOURCES_NAME = "sources.json"
EMBEDDINGS_NAME = "embeddings.npy"
INDEX_NAME = "index.json"
APP_FILES = ("app.py", "README.md", "requirements.txt")
# The app imports the encoder, so a Space needs these files and nothing else from src.
ENCODER_FILES = ("__init__.py", "serve/__init__.py", "serve/encoder.py")


def display_row(doc: Doc, source: Source) -> dict:
    """What the app may show for a document. There is deliberately no URL here."""
    return {
        "doc_id": doc.doc_id,
        "group_id": doc.group_id or doc.doc_id,
        "title": doc.title,
        "text": doc.text,
        "domain": doc.domain,
        "lang": doc.lang,
        "source_name": source.name,
        "snapshot_date": doc.retrieved_on or source.retrieved_on,
    }


def _write_documents(data_dir: Path, docs: Sequence[Doc], sources: Mapping[str, Source]) -> None:
    missing = sorted({doc.source_id for doc in docs} - set(sources))
    if missing:
        raise ValueError(f"documents name sources with no licence record: {missing}")
    rows = [display_row(doc, sources[doc.source_id]) for doc in docs]
    lines = [json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows]
    (data_dir / DOCS_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")

    used = sorted({doc.source_id for doc in docs})
    credits = [
        {"name": sources[name].name, "attribution": sources[name].attribution} for name in used
    ]
    text = json.dumps(credits, ensure_ascii=False, indent=2) + "\n"
    (data_dir / SOURCES_NAME).write_text(text, encoding="utf-8")


def _copy_model(export_dir: Path, panel_dir: Path) -> None:
    panel_dir.mkdir(parents=True, exist_ok=True)
    listed = [MANIFEST_NAME, *read_manifest(export_dir)["files"]]
    for name in listed:
        shutil.copy2(export_dir / name, panel_dir / name)


def _write_embeddings(panel_dir: Path, docs: Sequence[Doc], docs_sha256: str) -> None:
    """Embed with the int8 model, so the demo serves what ``verify.py`` checked."""
    encoder = OnnxEncoder(panel_dir)
    vectors = encoder.encode_documents([doc_to_text(doc) for doc in docs])
    np.save(panel_dir / EMBEDDINGS_NAME, vectors.astype(np.float32))
    index = {
        "docs_sha256": docs_sha256,
        "model_sha256": encoder.manifest["files"][MODEL_NAME]["sha256"],
    }
    (panel_dir / INDEX_NAME).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


def _copy_app(out_dir: Path, demo_dir: Path) -> None:
    for name in (*APP_FILES, CONFIG_NAME):
        shutil.copy2(demo_dir / name, out_dir / name)
    for name in ENCODER_FILES:
        target = out_dir / "hinglish_search" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PACKAGE_DIR / name, target)


def build_demo(
    out_dir: str | Path,
    exports: Mapping[str, str | Path],
    docs_path: Path = DOCS_PATH,
    sources_path: Path = SOURCES_PATH,
    demo_dir: Path = DEMO_SOURCE_DIR,
) -> dict:
    """Write the Space folder. ``exports`` maps each panel id to its export folder."""
    out_dir = Path(out_dir)
    config = json.loads((Path(demo_dir) / CONFIG_NAME).read_text(encoding="utf-8"))
    panel_ids = [panel["id"] for panel in config["panels"]]
    if set(panel_ids) != set(exports):
        raise ValueError(f"config has panels {panel_ids}, got exports for {sorted(exports)}")
    for export_dir in exports.values():
        check_files(export_dir)

    # Sorted the way the retrievers sort, so a tie breaks as it does in the benchmark.
    docs = sorted(read_jsonl(docs_path, Doc), key=lambda doc: doc.doc_id)
    if not docs:
        raise ValueError(f"no documents in {docs_path}")
    sources = {source.source_id: source for source in read_jsonl(sources_path, Source)}

    data_dir = out_dir / DATA_DIR_NAME
    data_dir.mkdir(parents=True, exist_ok=True)
    _write_documents(data_dir, docs, sources)
    docs_sha256 = sha256_of(data_dir / DOCS_NAME)
    for panel_id, export_dir in exports.items():
        panel_dir = data_dir / panel_id
        _copy_model(Path(export_dir), panel_dir)
        _write_embeddings(panel_dir, docs, docs_sha256)
    _copy_app(out_dir, Path(demo_dir))
    return {"documents": len(docs), "panels": panel_ids, "out_dir": str(out_dir)}


def _parse_panel(value: str) -> tuple[str, Path]:
    panel_id, separator, folder = value.partition("=")
    if not separator:
        raise typer.BadParameter(f"expected id=folder, got {value}")
    return panel_id, Path(folder)


def main(
    out_dir: Annotated[Path, typer.Argument(help="Folder to build the Space in.")],
    panel: Annotated[list[str], typer.Option(help="id=export_folder, one per panel.")],
    docs: Path = DOCS_PATH,
    sources: Path = SOURCES_PATH,
) -> None:
    exports = dict(_parse_panel(value) for value in panel)
    print(json.dumps(build_demo(out_dir, exports, docs, sources), indent=2))


if __name__ == "__main__":
    typer.run(main)
