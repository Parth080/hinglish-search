"""What a visitor sees: honest results, no links, and no false confidence.

The word model makes every score predictable: a query scores high against a document
that shares its words, and an unknown word points away from every document.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import yaml

from hinglish_search.paths import ROOT
from hinglish_search.schema import Doc, write_jsonl
from hinglish_search.serve.demo_build import build_demo
from test_serve_helpers import make_doc, make_source, write_word_model

DEMO_DIR = ROOT / "demo"
INCOME_TAX_URL = "https://www.incometax.gov.in/iec/foportal/help/refund-faq"


def load_app() -> ModuleType:
    spec = importlib.util.spec_from_file_location("demo_app_under_test", DEMO_DIR / "app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


app = load_app()


DOCS = [
    make_doc(
        "refund",
        f"refund kab. Check {INCOME_TAX_URL} for your refund.",
        source_id="income_tax",
        domain="tax",
        title="refund kab",
        url=INCOME_TAX_URL,
    ),
    make_doc("flight", "flight cancel", title="flight cancel"),
    make_doc("pension", "pension", source_id="pfrda", domain="pension", title="pension"),
]
SOURCES = [
    make_source("dgca", "DGCA"),
    make_source("income_tax", "Income Tax Department"),
    make_source("pfrda", "Pension Body"),
]


def make_space(tmp_path: Path, docs: list[Doc] = DOCS, config_changes: dict | None = None) -> Path:
    """Build a real folder through ``build_demo``, from the real demo source files."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    docs_path, sources_path = tmp_path / "docs.jsonl", tmp_path / "sources.jsonl"
    write_jsonl(docs_path, docs)
    write_jsonl(sources_path, SOURCES)
    exports = {
        "model": write_word_model(tmp_path / "model"),
        "baseline": write_word_model(tmp_path / "baseline"),
    }
    out_dir = tmp_path / "space"
    build_demo(out_dir, exports, docs_path, sources_path)
    if config_changes:
        config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        (out_dir / "config.json").write_text(json.dumps(config | config_changes), encoding="utf-8")
    return out_dir


@pytest.fixture(scope="module")
def space(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_space(tmp_path_factory.mktemp("space"))


@pytest.fixture(scope="module")
def demo(space: Path) -> app.Demo:
    return app.Demo(space)


def test_a_good_query_shows_the_right_document(demo: app.Demo) -> None:
    page = demo.search("flight cancel")[0]
    assert "flight cancel" in page
    assert app.NO_MATCH_TITLE not in page


def test_a_query_below_the_threshold_says_no_good_match(demo: app.Demo) -> None:
    """A confident wrong result is the failure this whole rule exists to prevent."""
    for page in demo.search("sim port kaise kare"):
        assert app.NO_MATCH_TITLE == "No good match"
        assert app.NO_MATCH_TITLE in page
        assert 'class="hit"' not in page
        for doc in DOCS:
            assert doc.title not in page


def test_the_threshold_comes_from_the_config(tmp_path: Path) -> None:
    panels = [
        {"id": "model", "label": "A", "no_match_threshold": 1.5, "calibrated_on": None},
        {"id": "baseline", "label": "B", "no_match_threshold": -1.5, "calibrated_on": None},
    ]
    strict = app.Demo(make_space(tmp_path, config_changes={"panels": panels}))
    strict_page, loose_page = strict.search("sim port kaise kare")
    assert app.NO_MATCH_TITLE in strict_page
    assert app.NO_MATCH_TITLE not in loose_page


def test_a_score_exactly_at_the_threshold_is_shown() -> None:
    doc = {"title": "t", "text": "x", "source_name": "s", "snapshot_date": "2026-01-01"}
    assert app.NO_MATCH_TITLE not in app.render_panel([app.Hit(doc, 0.5)], threshold=0.5)
    assert app.NO_MATCH_TITLE in app.render_panel([app.Hit(doc, 0.4999)], threshold=0.5)


def test_results_warn_that_a_score_is_not_proof(demo: app.Demo) -> None:
    assert app.SCORE_WARNING in demo.search("flight cancel")[0]


def test_no_income_tax_link_is_ever_rendered(demo: app.Demo) -> None:
    """The URL sits in the document text, so only escaping keeps it from becoming a link."""
    page = demo.search("refund kab")[0]
    assert "Income Tax Department" in page
    assert INCOME_TAX_URL in page  # the verbatim text survives, as plain text
    assert "<a" not in page and "href" not in page


def test_no_page_section_contains_a_link(demo: app.Demo) -> None:
    sections = [demo.header_html(), app.render_sources(demo.sources)]
    sections += demo.search("refund kab") + demo.search("sim port")
    sections += [app.threshold_note(panel) for panel in demo.panels]
    assert not re.search(r"<a\b|href=", "".join(sections))


def test_an_attribution_cannot_add_a_link_to_the_page() -> None:
    """Attribution text comes from source records, which can hold anything."""
    sources = [{"name": "<i>Portal</i>", "attribution": f'<a href="{INCOME_TAX_URL}">Terms</a>'}]
    page = app.render_sources(sources)
    assert "<a" not in page and "<i>" not in page
    assert "&lt;a href=" in page


def test_each_result_shows_source_name_and_snapshot_date(demo: app.Demo) -> None:
    page = demo.search("flight cancel")[0]
    assert "Source: DGCA" in page
    assert "Snapshot: 2026-10-01" in page


def test_the_header_carries_the_not_advice_notice(demo: app.Demo) -> None:
    assert app.NOT_ADVICE_NOTICE in demo.header_html()
    assert "not legal, tax or financial advice" in app.NOT_ADVICE_NOTICE


def test_the_header_lists_covered_and_uncovered_domains(demo: app.Demo) -> None:
    header = demo.header_html()
    assert "aviation (1)" in header
    assert "tax (1)" in header
    assert "telecom" in header
    assert "e-commerce" in header


def test_coverage_comes_from_the_documents_not_a_fixed_list(tmp_path: Path) -> None:
    docs = [make_doc("only", "flight cancel", domain="railways")]
    header = app.Demo(make_space(tmp_path, docs=docs)).header_html()
    assert "railways (1)" in header
    assert "tax (" not in header


def test_a_config_claiming_an_existing_domain_is_absent_fails(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not covered"):
        app.Demo(make_space(tmp_path, config_changes={"not_covered": ["tax"]}))


def test_the_page_says_the_threshold_is_not_calibrated(demo: app.Demo) -> None:
    assert app.NOT_CALIBRATED_NOTICE in demo.header_html()
    for panel in demo.panels:
        assert "not calibrated" in app.threshold_note(panel)


def test_the_warning_stays_until_every_panel_is_calibrated(tmp_path: Path) -> None:
    panels = [
        {"id": "model", "label": "A", "no_match_threshold": 0.4, "calibrated_on": "dev v1.0"},
        {"id": "baseline", "label": "B", "no_match_threshold": 0.4, "calibrated_on": None},
    ]
    demo = app.Demo(make_space(tmp_path, config_changes={"panels": panels}))
    assert app.NOT_CALIBRATED_NOTICE in demo.header_html()
    assert "set on dev v1.0" in app.threshold_note(demo.panels[0])


def test_the_warning_goes_once_every_panel_is_calibrated(tmp_path: Path) -> None:
    panels = [
        {"id": "model", "label": "A", "no_match_threshold": 0.4, "calibrated_on": "dev v1.0"},
        {"id": "baseline", "label": "B", "no_match_threshold": 0.3, "calibrated_on": "dev v1.0"},
    ]
    demo = app.Demo(make_space(tmp_path, config_changes={"panels": panels}))
    assert app.NOT_CALIBRATED_NOTICE not in demo.header_html()


def test_shipped_config_marks_thresholds_uncalibrated_and_has_no_examples() -> None:
    config = json.loads((DEMO_DIR / "config.json").read_text(encoding="utf-8"))
    assert [panel["calibrated_on"] for panel in config["panels"]] == [None, None]
    assert config["examples"] == []


def test_examples_without_an_answer_in_the_corpus_are_dropped(tmp_path: Path) -> None:
    examples = [
        {"query": "flight cancel", "answer_doc_id": "flight"},
        {"query": "sim port kaise kare", "answer_doc_id": "not-in-this-corpus"},
    ]
    demo = app.Demo(make_space(tmp_path, config_changes={"examples": examples}))
    assert demo.example_queries() == ["flight cancel"]


def dataset_samples(blocks: app.gr.Blocks) -> list[list]:
    """The sample rows of the page's examples component. ``gr.Examples`` renders a Dataset."""
    rows: list[list] = []
    for block in blocks.blocks.values():
        if isinstance(block, app.gr.Dataset):
            rows.extend(block.raw_samples)
    return rows


def test_a_corpus_with_no_configured_examples_shows_none(demo: app.Demo) -> None:
    """Nothing in the code can put an unanswerable example on the page."""
    assert dataset_samples(app.build_app(demo)) == []


def test_only_answerable_examples_reach_the_page(tmp_path: Path) -> None:
    examples = [
        {"query": "flight cancel", "answer_doc_id": "flight"},
        {"query": "sim port kaise kare", "answer_doc_id": "not-in-this-corpus"},
    ]
    demo = app.Demo(make_space(tmp_path, config_changes={"examples": examples}))
    assert dataset_samples(app.build_app(demo)) == [["flight cancel"]]


def test_document_text_is_escaped(tmp_path: Path) -> None:
    docs = [make_doc("x", "flight <script>alert(1)</script> cancel", title="<b>flight</b>")]
    page = app.Demo(make_space(tmp_path, docs=docs)).search("flight cancel")[0]
    assert "<script>" not in page
    assert "<b>flight" not in page
    assert "&lt;script&gt;" in page


def test_a_blank_query_runs_no_model(demo: app.Demo, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app, "rank_hits", lambda *_: pytest.fail("should not search"))
    assert demo.search("   ") == [app.EMPTY_QUERY_HTML, app.EMPTY_QUERY_HTML]


def test_translations_take_one_result_slot(tmp_path: Path) -> None:
    """Answer groups count once in scoring, so the top results should not repeat one."""
    docs = [
        make_doc("en", "flight cancel", title="flight", group_id="g"),
        make_doc("hi", "flight cancel flight", title="flight", group_id="g", lang="hi"),
        make_doc("other", "flight pension", title="flight"),
    ]
    demo = app.Demo(make_space(tmp_path, docs=docs))
    hits = app.rank_hits(demo.panels[0], "flight cancel", demo.docs, top_k=3)
    assert [hit.doc["group_id"] for hit in hits].count("g") == 1
    assert len(hits) == 2


def test_top_k_limits_each_panel(tmp_path: Path) -> None:
    demo = app.Demo(make_space(tmp_path, config_changes={"top_k": 1}))
    assert demo.search("flight cancel")[0].count('class="hit"') == 1


def test_hits_come_best_first(demo: app.Demo) -> None:
    hits = app.rank_hits(demo.panels[0], "pension", demo.docs, top_k=3)
    assert hits[0].doc["doc_id"] == "pension"
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)


def test_panels_use_separate_thresholds_and_models(demo: app.Demo) -> None:
    assert len(demo.panels) == 2
    assert demo.panels[0].encoder is not demo.panels[1].encoder


def test_embeddings_from_other_documents_are_refused(tmp_path: Path) -> None:
    """Misaligned rows would not crash. They would show the wrong document with confidence."""
    space = make_space(tmp_path)
    path = space / "data" / "docs.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="other documents"):
        app.Demo(space)


def test_embeddings_from_another_model_are_refused(tmp_path: Path) -> None:
    space = make_space(tmp_path)
    path = space / "data" / "model" / "index.json"
    index = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(index | {"model_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="another model"):
        app.Demo(space)


def test_embeddings_of_the_wrong_shape_are_refused(tmp_path: Path) -> None:
    space = make_space(tmp_path)
    path = space / "data" / "model" / "embeddings.npy"
    np.save(path, np.load(path)[:1])
    with pytest.raises(ValueError, match="shape"):
        app.Demo(space)


def test_a_folder_that_was_never_built_says_how_to_build(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="demo_build"):
        app.Demo(tmp_path)


def test_both_search_events_fill_one_output_per_panel(demo: app.Demo) -> None:
    events = [item for item in app.build_app(demo).fns.values() if item.fn is not None]
    searches = [item for item in events if item.outputs and len(item.inputs) == 1]
    assert len(searches) == 2  # the button and the enter key
    assert all(len(item.outputs) == len(demo.panels) for item in searches)


def test_gradio_analytics_are_off(demo: app.Demo) -> None:
    """Offline is a requirement, so the app must not phone home from a Space or a laptop."""
    assert app.build_app(demo).analytics_enabled is False


def test_the_root_can_come_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HINGLISH_DEMO_DIR", str(tmp_path))
    assert app.demo_root() == tmp_path


def test_space_front_matter_is_complete() -> None:
    text = (DEMO_DIR / "README.md").read_text(encoding="utf-8")
    front_matter = yaml.safe_load(text.split("---")[1])
    assert front_matter["sdk"] == "gradio"
    assert front_matter["app_file"] == "app.py"
    assert str(front_matter["python_version"]) == "3.12"


def test_space_pins_the_gradio_it_was_tested_with() -> None:
    from importlib.metadata import version

    front_matter = yaml.safe_load((DEMO_DIR / "README.md").read_text("utf-8").split("---")[1])
    requirements = (DEMO_DIR / "requirements.txt").read_text(encoding="utf-8").split()
    assert front_matter["sdk_version"] == version("gradio")
    assert f"gradio=={version('gradio')}" in requirements


def test_the_space_needs_no_torch() -> None:
    requirements = (DEMO_DIR / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "torch" not in requirements
    assert "sentence-transformers" not in requirements
    assert "import torch" not in (DEMO_DIR / "app.py").read_text(encoding="utf-8")
