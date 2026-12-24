import json

import pytest

from hinglish_search.annotate.store import (
    JUDGMENTS_FROZEN,
    QUERIES_FROZEN,
    WRITING,
    PoolRow,
    Refused,
    StageError,
    Store,
)
from hinglish_search.schema import Query, write_jsonl
from hinglish_search.testset import MANIFEST_NAME, QUERIES_NAME, freeze_queries
from test_annotate_support import judging_set, write_queries


def row(query_id: str = "q1") -> Query:
    return Query(query_id=query_id, text="mera आधार", provenance="human", author="chai")


def test_append_writes_the_same_bytes_as_the_core_writer(tmp_path):
    store = Store(tmp_path)
    store.append("appended.jsonl", row())
    write_jsonl(tmp_path / "written.jsonl", [row()])
    assert (tmp_path / "appended.jsonl").read_bytes() == (tmp_path / "written.jsonl").read_bytes()


def test_append_keeps_earlier_rows(tmp_path):
    store = Store(tmp_path)
    store.append("rows.jsonl", row("q1"))
    store.append("rows.jsonl", row("q2"))
    assert [item.query_id for item in store.read("rows.jsonl", Query)] == ["q1", "q2"]


def test_a_failed_replace_leaves_the_old_file_whole(tmp_path):
    store = Store(tmp_path)
    store.append("rows.jsonl", row("q1"))

    def breaks_midway():
        yield row("q2")
        raise RuntimeError("disk trouble")

    with pytest.raises(RuntimeError):
        store.replace("rows.jsonl", breaks_midway())
    assert [item.query_id for item in store.read("rows.jsonl", Query)] == ["q1"]


def test_replace_swaps_the_file_and_leaves_no_scratch_behind(tmp_path):
    store = Store(tmp_path)
    store.append("rows.jsonl", row("q1"))
    store.replace("rows.jsonl", [row("q2")])
    assert [item.query_id for item in store.read("rows.jsonl", Query)] == ["q2"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["rows.jsonl"]


def test_a_missing_file_reads_as_empty(tmp_path):
    store = Store(tmp_path / "not-made-yet")
    assert store.queries() == []
    assert store.pool() == {}
    assert store.manifest() is None


def test_stage_comes_from_the_manifest_on_disk(tmp_path):
    store = Store(tmp_path)
    assert store.stage() == WRITING
    write_queries(store, {"chai": ["mera paisa"]})

    freeze_queries("v1.0", tmp_path)  # as if run in another terminal
    assert store.stage() == QUERIES_FROZEN

    manifest = json.loads((tmp_path / MANIFEST_NAME).read_text(encoding="utf-8"))
    manifest["stage"] = JUDGMENTS_FROZEN
    (tmp_path / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    assert store.stage() == JUDGMENTS_FROZEN


def test_require_frozen_queries_refuses_before_the_freeze(tmp_path):
    with pytest.raises(StageError, match="not frozen"):
        Store(tmp_path).require_frozen_queries()


def test_require_frozen_queries_catches_text_edited_after_the_freeze(tmp_path):
    store = Store(tmp_path)
    write_queries(store, {"chai": ["mera paisa"]})
    freeze_queries("v1.0", tmp_path)
    store.require_frozen_queries()

    edited = store.queries()[0].model_copy(update={"text": "mera paisa kab"})
    store.replace(QUERIES_NAME, [edited])
    with pytest.raises(StageError, match="changed after the freeze"):
        store.require_frozen_queries()


def test_require_judging_needs_a_pool(tmp_path):
    store = Store(tmp_path)
    write_queries(store, {"chai": ["mera paisa"]})
    freeze_queries("v1.0", tmp_path)
    with pytest.raises(StageError, match="not pooled"):
        store.require_judging()


def test_require_judging_passes_on_a_pooled_set(tmp_path):
    judging_set(tmp_path, {"mera paisa": ["d1"]}).store.require_judging()


def test_require_judging_refuses_after_the_judgments_freeze(tmp_path):
    store = judging_set(tmp_path, {"mera paisa": ["d1"]}).store
    manifest = store.manifest() | {"stage": JUDGMENTS_FROZEN}
    store.path(MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(StageError, match="judgments are frozen"):
        store.require_judging()


def test_the_pool_row_has_no_room_for_a_retriever_name():
    with pytest.raises(ValueError):
        PoolRow(query_id="q1", doc_ids=["d1"], retriever="bm25-char")


def test_a_grant_is_recorded_once(tmp_path):
    store = Store(tmp_path)
    store.record_grant("chai", via="app")
    store.record_grant("chai", via="form")
    assert store.granted() == {"chai"}
    assert len(store.path("grants.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_require_grant_refuses_an_unknown_person(tmp_path):
    with pytest.raises(Refused, match="CC BY 4.0"):
        Store(tmp_path).require_grant("chai")
