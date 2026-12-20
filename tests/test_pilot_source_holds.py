import json

from experiments.pilot.medical_pilot_run import held_source_ids


def test_blocks_held_general_ids_and_related_medical_pages(tmp_path):
    (tmp_path / "general-source-hold.jsonl").write_text(
        json.dumps({"source_id": "general-1"}) + "\n"
    )
    (tmp_path / "medical-source-hold.jsonl").write_text(
        json.dumps({"source_id": "page.xml#1"}) + "\n"
    )
    (tmp_path / "scienceqa-translation-hold.jsonl").write_text(
        json.dumps({"source_id": "sci-1"}) + "\n"
    )
    rows = [
        {"source_id": "general-1"},
        {"source_id": "page.xml#2"},
        {"source_id": "sci-1"},
        {"source_id": "other"},
    ]
    assert held_source_ids(rows, tmp_path) == ["general-1", "page.xml#2", "sci-1"]


def test_missing_local_hold_files_do_not_invent_holds(tmp_path):
    assert held_source_ids([{"source_id": "other"}], tmp_path) == []


def test_quality_flags_match_source_and_fail_safe_without_source(tmp_path):
    (tmp_path / "source-quality-flags-v1.jsonl").write_text(
        json.dumps({"source": "massive_train", "source_id": "10", "flags": ["localized"]})
        + "\n"
    )
    rows = [
        {"source": "massive_train", "source_id": "10"},
        {"source": "other", "source_id": "10"},
        {"source_id": "10"},
    ]
    assert held_source_ids(rows, tmp_path) == ["10", "10"]


def test_sample_review_holds_are_used(tmp_path):
    (tmp_path / "quality-sample-holds-v1.jsonl").write_text(
        json.dumps({"source": "hinge", "source_id": "20", "flags": ["sample_review_hold"]})
        + "\n"
    )
    assert held_source_ids([{"source": "hinge", "source_id": "20"}], tmp_path) == ["20"]


def test_expanded_sample_holds_are_used(tmp_path):
    (tmp_path / "quality-sample-holds-v2.jsonl").write_text(
        json.dumps({"source": "massive_train", "source_id": "21", "flags": ["sample_review_hold"]})
        + "\n"
    )
    assert held_source_ids([{"source": "massive_train", "source_id": "21"}], tmp_path) == ["21"]


def test_numeric_mismatch_holds_are_used(tmp_path):
    (tmp_path / "full-number-holds-v1.jsonl").write_text(
        json.dumps({"source": "hinge", "source_id": "22", "flags": ["numeric_tokens_differ"]})
        + "\n"
    )
    assert held_source_ids([{"source": "hinge", "source_id": "22"}], tmp_path) == ["22"]


def test_model_warning_holds_are_used(tmp_path):
    (tmp_path / "model-review-holds-v1.jsonl").write_text(
        json.dumps({"source": "hinge", "source_id": "23", "flags": ["model_reject_needs_review"]})
        + "\n"
    )
    assert held_source_ids([{"source": "hinge", "source_id": "23"}], tmp_path) == ["23"]


def test_qa_model_warning_holds_are_used(tmp_path):
    (tmp_path / "qa-model-holds-v1.jsonl").write_text(
        json.dumps({"source": "squad_train", "source_id": "24", "flags": ["model_flag_needs_review"]})
        + "\n"
    )
    assert held_source_ids([{"source": "squad_train", "source_id": "24"}], tmp_path) == ["24"]
