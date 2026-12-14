import json
from collections import Counter

import numpy as np
import pytest
from experiments.pilot.difficulty import report
from experiments.pilot.reserve import fingerprint, verify
from experiments.pilot.seed import examples, prepare
from experiments.pilot.shopping import register

from hinglish_search.schema import Qrel, Query, doc_to_text, read_jsonl
from hinglish_search.text import normalize


def test_split_integrity():
    docs = list(examples()[0].values())[:2]
    queries = [
        Query(query_id=str(i), text=f"test {i}", domain="x", provenance="external", split=split)
        for i, split in enumerate(["dev", "test"])
    ]
    qrels = [Qrel(query_id=str(i), doc_id=d.doc_id) for i, d in enumerate(docs)]
    assert verify(queries, docs, qrels)["test_groups"] == 1
    digest = fingerprint(docs)
    docs[1].retrieved_on = "2026-01-01"
    assert fingerprint(docs) == digest
    docs[1].group_id = docs[0].group_id
    assert fingerprint(docs) != digest
    with pytest.raises(ValueError, match="Shared answer"):
        verify(queries, docs, qrels)
    docs[1].group_id = docs[1].doc_id
    queries[1].text = " TEST   0 "
    with pytest.raises(ValueError, match="Shared normalized"):
        verify(queries, docs, qrels)


def test_seed_structure_and_negatives():
    docs, pairs = examples()
    rows, counts = prepare(docs, pairs, [], [])
    assert len(docs) == 160
    assert len({normalize(r.anchor) for r in rows}) == 800
    assert counts["intent"] == counts["entity"] == 400
    by_id = {d.doc_id: d for d in docs.values()}
    assert set(Counter(by_id[r.doc_id].domain for r in rows).values()) == {80}
    for r in rows:
        pos, neg = by_id[r.doc_id], by_id[r.negative_doc_ids[0]]
        assert pos.domain == neg.domain and pos.title in r.anchor
        assert r.negatives == [doc_to_text(neg)] and pos.text != neg.text
        assert (pos.title == neg.title) != (pos.doc_id.split("-")[-1] == neg.doc_id.split("-")[-1])
    scores = np.zeros((len(rows), len(docs)))
    ids = list(by_id)
    for i, r in enumerate(rows):
        scores[i, ids.index(r.doc_id)] = 1
    scores[0, ids.index(rows[0].negative_doc_ids[0])] = 2
    result = report(rows, list(docs.values()), scores)
    assert result["correct_first"] == 799
    assert sum(p["negative_wins"] for p in result["pairs"].values()) == 1


def test_exclude_plain_question_and_reject_passage_match():
    docs, pairs = examples()
    plain = pairs[0][1]
    rows, _ = prepare(docs, pairs, [plain], [])
    assert not any(plain in r.anchor for r in rows)
    with pytest.raises(ValueError, match="passage"):
        prepare(docs, pairs, [], [next(iter(docs.values())).text])


def test_shopping_protects_glosses_without_judgments(tmp_path):
    path = tmp_path / "input"
    path.write_text("{}\n")
    with pytest.raises(ValueError):
        register(path, tmp_path)
    path.write_text(
        "\n".join(
            json.dumps(
                {
                    "query_id": i,
                    "domain": "books",
                    "lang": "mixed",
                    "text": f"book {i}",
                    "gloss": f"english {i}",
                }
            )
            for i in range(348)
        )
    )
    result = register(path, tmp_path)
    assert result["protected_rows"] == 696
    (file,) = tmp_path.rglob("queries.jsonl")
    rows = read_jsonl(file, Query)
    assert rows[1].text == "english 0"
    assert all(q.split == "test" and q.provenance == "external" for q in rows)
    assert not list(tmp_path.rglob("qrels.jsonl"))


def test_mining_keeps_pair_type_and_takes_highest_score():
    from experiments.pilot.difficulty import mine

    docs, pairs = examples()
    rows, _ = prepare(docs, pairs, [], [])
    corpus = list(docs.values())
    by_id = {d.doc_id: key for key, d in docs.items()}
    scores = np.random.default_rng(20).normal(size=(len(rows), len(corpus)))
    selected = mine(rows, corpus, scores)
    for row, new, values in zip(rows, selected, scores, strict=True):
        key = by_id[row.doc_id]
        entity = key[1] == by_id[row.negative_doc_ids[0]][1]
        expected = max(
            (values[i], d.doc_id)
            for i, (k, d) in enumerate(docs.items())
            if k[0] == key[0] and k != key and (k[1] == key[1] if entity else k[2] == key[2])
        )
        assert new.negative_doc_ids == [expected[1]]
        assert (new.anchor, new.positive) == (row.anchor, row.positive)
