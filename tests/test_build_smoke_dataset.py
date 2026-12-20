import json

import pytest

from experiments.pilot.build_smoke_dataset import build
from hinglish_search.eval.querysets import load_query_set
from hinglish_search.schema import Doc, read_jsonl
from hinglish_search.train.prepare import TrainRow, check_rows


def fixture_rows(tmp_path):
    rows = [
        {
            "source": "hinge",
            "source_id": str(i),
            "query": f"yeh query number {i}",
            "positive": f"This is the English statement number {i}.",
            "training_approved": False,
            "decision": "include",
        }
        for i in range(10)
    ]
    pairs, selection = tmp_path / "pairs.jsonl", tmp_path / "selection.json"
    pairs.write_text("".join(json.dumps(r) + "\n" for r in rows))
    selection.write_text(json.dumps(rows))
    return rows, pairs, selection


def test_builds_disjoint_train_and_dev_with_valid_project_schema(tmp_path):
    _, pairs, selection = fixture_rows(tmp_path)
    out = tmp_path / "out"
    build(pairs, selection, out)
    train_docs = read_jsonl(out / "docs.jsonl", Doc)
    train_rows = read_jsonl(out / "rows.jsonl", TrainRow)
    check_rows(train_rows, train_docs)
    dev = load_query_set(out / "proxy/hinge", split="dev")
    assert len(train_rows) == 8 and len(dev.queries) == 2
    assert {x.doc_id for x in train_docs}.isdisjoint(x.doc_id for x in dev.docs)


def test_refuses_unreviewed_or_out_of_source_selection(tmp_path):
    rows, pairs, selection = fixture_rows(tmp_path)
    rows[0]["decision"] = "pending"
    selection.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="inspection decision"):
        build(pairs, selection, tmp_path / "out")
    rows[0]["decision"] = "include"
    rows[0]["positive"] = "Different source text"
    selection.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="outside the screened"):
        build(pairs, selection, tmp_path / "out")
