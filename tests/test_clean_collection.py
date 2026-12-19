import json

from experiments.pilot import clean_collection as c


def test_cleaning_preserves_choices_and_rejects_private_or_placeholder(monkeypatch, tmp_path):
    items = [
        ("s", "1", "unpaired_request", "Which one?", "", {"choices": "a,b"}),
        ("s", "2", "unpaired_request", "Which one?", "", {"choices": "c,d"}),
        ("s", "3", "qa", "Contact me", "email me at joe@example.com", {}),
        ("s", "4", "qa", "Where?", "visit {{company}}", {}),
    ]
    monkeypatch.setattr(c, "records", lambda: iter(items))
    out = tmp_path / "result"
    c.process(out)
    rows = [json.loads(x) for x in (out / "candidates.jsonl").read_text().splitlines()]
    assert [row["source_id"] for row in rows] == ["1", "2"]
    assert all(row["status"] == "review_required" for row in rows)


def test_long_passage_chunks_keep_all_text():
    text = "word " * 800
    pieces = c.chunks(text, limit=80)
    assert all(len(piece) <= 80 for piece in pieces)
    assert " ".join(pieces) == " ".join(text.split())
