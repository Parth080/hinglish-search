"""Hinglish Search demo: this model next to the best baseline, on CPU.

Everything loads from local files built by ``hinglish_search.serve.demo_build``:
the document text, precomputed embeddings and ONNX models. Only the query is
encoded live, and nothing here needs torch or the network.

Three rules shape what a visitor sees:

* A high score does not prove that a document answers the question, and an FAQ
  cannot answer "where is my refund". Below a threshold a panel says there is no
  good match instead of showing a confident wrong result. The threshold comes from
  ``config.json`` and the page says so until it has been set on dev queries.
* Pages go stale, so each result shows its source name and snapshot date, and the
  page carries a not-advice notice.
* Nothing renders as a link. Income Tax restricts deep linking and RBI requires
  permission for internal links. All text is escaped, so a URL inside a document
  stays plain text.

Set ``HINGLISH_DEMO_DIR`` to run from a built folder other than this one.
"""

from __future__ import annotations

import html
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import gradio as gr
import numpy as np

from hinglish_search.serve.encoder import MODEL_NAME, OnnxEncoder, sha256_of

CONFIG_NAME = "config.json"
DATA_DIR_NAME = "data"
DOCS_NAME = "docs.jsonl"
SOURCES_NAME = "sources.json"
EMBEDDINGS_NAME = "embeddings.npy"
INDEX_NAME = "index.json"

TITLE = "Hinglish Search"
NO_MATCH_TITLE = "No good match"
NOT_ADVICE_NOTICE = (
    "Results are saved copies of public pages. They can be out of date, and they are "
    "not legal, tax or financial advice. Check the official source before you act."
)
SCORE_WARNING = (
    "These are the closest documents. A high score does not prove that a document "
    "answers your question."
)
NOT_CALIBRATED_NOTICE = (
    "The no-match threshold is a placeholder. It has not been set on dev queries yet, "
    "so a panel may say there is no good match too often or too rarely."
)
EMPTY_QUERY_HTML = "<p>Type a question to search.</p>"
BUILD_HINT = "Build the folder first: python -m hinglish_search.serve.demo_build"

CSS = """
.hit { border: 1px solid #d0d7de; border-radius: 6px; padding: 10px; margin-bottom: 10px; }
.hit-title { font-weight: 600; margin-bottom: 4px; }
.hit-text { max-height: 12em; overflow-y: auto; white-space: pre-wrap; }
.hit-meta, .panel-note { color: #57606a; font-size: 0.85em; margin-top: 6px; }
.no-match { border: 1px solid #d4a72c; border-radius: 6px; padding: 10px; }
.notice { border-left: 4px solid #d4a72c; padding: 6px 10px; margin: 8px 0; }
"""


def demo_root() -> Path:
    return Path(os.environ.get("HINGLISH_DEMO_DIR", Path(__file__).resolve().parent))


@dataclass(frozen=True)
class Panel:
    label: str
    threshold: float
    calibrated_on: str | None
    encoder: OnnxEncoder
    embeddings: np.ndarray


@dataclass(frozen=True)
class Hit:
    doc: dict
    score: float


def load_panel(data_dir: Path, entry: dict, docs_sha256: str, n_docs: int, threads: int) -> Panel:
    """Load one panel, refusing embeddings that do not belong to these documents.

    Misaligned rows would not crash. They would quietly attach every score to the
    wrong document.
    """
    folder = data_dir / entry["id"]
    encoder = OnnxEncoder(folder, threads=threads)
    embeddings = np.load(folder / EMBEDDINGS_NAME)
    index = json.loads((folder / INDEX_NAME).read_text(encoding="utf-8"))
    built_for_model = encoder.manifest["files"][MODEL_NAME]["sha256"]
    if index["docs_sha256"] != docs_sha256 or index["model_sha256"] != built_for_model:
        raise ValueError(f"{folder}: embeddings were built from other documents or another model")
    if embeddings.shape != (n_docs, encoder.dimension):
        raise ValueError(f"{folder}: embeddings shape {embeddings.shape} does not fit the data")
    return Panel(
        label=entry["label"],
        threshold=float(entry["no_match_threshold"]),
        calibrated_on=entry["calibrated_on"],
        encoder=encoder,
        embeddings=embeddings,
    )


def rank_hits(panel: Panel, query: str, docs: list[dict], top_k: int) -> list[Hit]:
    """Best documents first, one per answer group, as the metrics count them."""
    scores = (panel.encoder.encode_queries([query]) @ panel.embeddings.T)[0]
    hits: list[Hit] = []
    seen: set[str] = set()
    for index in np.argsort(-scores, kind="stable"):
        doc = docs[index]
        if doc["group_id"] not in seen:
            seen.add(doc["group_id"])
            hits.append(Hit(doc, float(scores[index])))
        if len(hits) == top_k:
            break
    return hits


def render_hit(hit: Hit) -> str:
    doc = hit.doc
    return (
        '<div class="hit">'
        f'<div class="hit-title">{html.escape(doc["title"])}</div>'
        f'<div class="hit-text">{html.escape(doc["text"])}</div>'
        f'<div class="hit-meta">Source: {html.escape(doc["source_name"])}. '
        f"Snapshot: {html.escape(doc['snapshot_date'])}. Score: {hit.score:.2f}</div>"
        "</div>"
    )


def render_panel(hits: list[Hit], threshold: float) -> str:
    """Results, or the no-match message when even the best score is below the threshold."""
    if hits[0].score < threshold:
        return (
            f'<div class="no-match"><strong>{NO_MATCH_TITLE}</strong>'
            f"<p>The best score, {hits[0].score:.2f}, is below this panel's threshold of "
            f"{threshold:.2f}. These documents may not cover your question.</p></div>"
        )
    cards = "".join(render_hit(hit) for hit in hits)
    return f'<p class="panel-note">{SCORE_WARNING}</p>{cards}'


def render_coverage(docs: list[dict], not_covered: list[str]) -> str:
    counts = Counter(doc["domain"] for doc in docs)
    covered = ", ".join(f"{html.escape(name)} ({count})" for name, count in sorted(counts.items()))
    return (
        f'<p class="notice"><strong>Covered, with document counts:</strong> {covered}. '
        f"<strong>Not covered:</strong> {html.escape(', '.join(not_covered))}. "
        "Questions outside the covered domains will not find an answer here.</p>"
    )


def render_sources(sources: list[dict]) -> str:
    items = "".join(
        f"<li><strong>{html.escape(source['name'])}:</strong> "
        f"{html.escape(source['attribution'])}</li>"
        for source in sources
    )
    return f"<ul>{items}</ul>"


def threshold_note(panel: Panel) -> str:
    if panel.calibrated_on is None:
        state = "placeholder, not calibrated on dev queries"
    else:
        state = f"set on {html.escape(panel.calibrated_on)}"
    return f'<p class="panel-note">No-match threshold {panel.threshold:.2f} ({state}).</p>'


class Demo:
    """The loaded documents and panels, independent of the Gradio layout."""

    def __init__(self, root: Path) -> None:
        data_dir = root / DATA_DIR_NAME
        docs_path = data_dir / DOCS_NAME
        if not docs_path.exists():
            raise FileNotFoundError(f"{docs_path} is missing. {BUILD_HINT}")
        self.config = json.loads((root / CONFIG_NAME).read_text(encoding="utf-8"))
        lines = docs_path.read_text(encoding="utf-8").splitlines()
        self.docs = [json.loads(line) for line in lines if line]
        self.sources = json.loads((data_dir / SOURCES_NAME).read_text(encoding="utf-8"))
        self.top_k: int = self.config["top_k"]

        claimed_absent = set(self.config["not_covered"]) & {doc["domain"] for doc in self.docs}
        if claimed_absent:
            raise ValueError(f"config says not covered, but documents exist: {claimed_absent}")

        docs_sha256 = sha256_of(docs_path)
        self.panels = [
            load_panel(data_dir, entry, docs_sha256, len(self.docs), self.config["threads"])
            for entry in self.config["panels"]
        ]

    def example_queries(self) -> list[str]:
        """Configured examples whose answer is in this corpus. The rest would embarrass us."""
        doc_ids = {doc["doc_id"] for doc in self.docs}
        examples = self.config["examples"]
        return [item["query"] for item in examples if item["answer_doc_id"] in doc_ids]

    def header_html(self) -> str:
        notices = [f'<p class="notice">{NOT_ADVICE_NOTICE}</p>']
        if any(panel.calibrated_on is None for panel in self.panels):
            notices.append(f'<p class="notice">{NOT_CALIBRATED_NOTICE}</p>')
        coverage = render_coverage(self.docs, self.config["not_covered"])
        return f"<h1>{TITLE}</h1>{coverage}{''.join(notices)}"

    def search(self, query: str) -> list[str]:
        """One block of HTML for each panel."""
        if not query.strip():
            return [EMPTY_QUERY_HTML for _ in self.panels]
        return [
            render_panel(rank_hits(panel, query, self.docs, self.top_k), panel.threshold)
            for panel in self.panels
        ]


def build_app(demo: Demo) -> gr.Blocks:
    with gr.Blocks(title=TITLE, analytics_enabled=False) as blocks:
        gr.HTML(demo.header_html())
        query = gr.Textbox(label="Search", placeholder="Hinglish, English or Hindi")
        button = gr.Button("Search", variant="primary")
        examples = demo.example_queries()
        if examples:
            gr.Examples(examples=[[item] for item in examples], inputs=query)
        outputs = []
        with gr.Row():
            for panel in demo.panels:
                with gr.Column():
                    gr.HTML(f"<h3>{html.escape(panel.label)}</h3>{threshold_note(panel)}")
                    outputs.append(gr.HTML())
        with gr.Accordion("Sources", open=False):
            gr.HTML(render_sources(demo.sources))
        button.click(demo.search, query, outputs, api_name="search")
        query.submit(demo.search, query, outputs, api_name=False)
    return blocks


if __name__ == "__main__":
    build_app(Demo(demo_root())).launch(css=CSS)
