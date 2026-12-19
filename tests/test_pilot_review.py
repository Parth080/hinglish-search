import pytest
from experiments.pilot.review import build_queue, flags


def test_queue_preserves_source_order_and_marks_pending():
    source = {"bank": [{"instruction": " Help ", "intent": "card", "response": "Use {{link}}"}]}
    rows = [{"source": "bank", "record": 1, "intent": "card", "question": "Help"}]
    item = build_queue(rows, source)[0]
    assert item["original_response"] == "Use {{link}}"
    assert item["review_status"] == "pending"
    assert "response_placeholder" in item["flags"]


@pytest.mark.parametrize("record,question", [(2, "Help"), (1, "Different")])
def test_queue_rejects_bad_provenance(record, question):
    source = {"bank": [{"instruction": "Help", "intent": "card", "response": "answer"}]}
    with pytest.raises(ValueError):
        build_queue(
            [{"source": "bank", "record": record, "intent": "card", "question": question}], source
        )


def test_flags_are_indicators_not_rejections():
    assert flags("Visa help", "Find your card number.") == [
        "response_mentions_identifier",
        "question_mentions_brand",
        "short_response",
    ]
