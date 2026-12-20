import csv

import pytest

from experiments.pilot.audit_review import FIELDS, make_form, summarize


def test_blind_form_and_summary_do_not_approve(tmp_path):
    sample = [{"sample_id": "a", "source": "source", "source_id": "1", "kind": "translation",
               "query": "question", "positive": "answer", "decision": "secret"}]
    path = tmp_path / "form.csv"
    make_form(sample, path)
    with path.open(newline="") as stream:
        row = next(csv.DictReader(stream))
    assert "secret" not in path.read_text()
    assert row["meaning"] == "unreviewed"
    result = summarize(sample, path)
    assert result["sources"]["source"]["none_meaning_unreviewed"] == 1
    assert result["status"] == "descriptive_only"
    row.update(reviewer_type="assistant", meaning="pass")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow(row)
    assert summarize(sample, path)["sources"]["source"]["assistant_meaning_pass"] == 1
    row["query"] = "changed"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow(row)
    with pytest.raises(ValueError, match="modified"):
        summarize(sample, path)


def test_rejects_label_without_reviewer(tmp_path):
    sample = [{"sample_id": "a", "source": "s", "source_id": "1", "kind": "qa",
               "query": "q", "positive": "p"}]
    path = tmp_path / "form.csv"
    make_form(sample, path)
    text = path.read_text().replace("unreviewed", "pass", 1)
    path.write_text(text)
    with pytest.raises(ValueError, match="reviewer type"):
        summarize(sample, path)
