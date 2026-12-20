import pytest

from experiments.pilot.run_embedding_smoke import validate_payload


def pairs(start, count):
    return [
        {"source_id": str(i), "query": f"query {i}", "positive": f"passage {i}"}
        for i in range(start, start + count)
    ]


def test_rejects_unbounded_or_duplicate_smoke_input():
    train, dev = pairs(0, 24), pairs(24, 6)
    validate_payload(train, dev)
    with pytest.raises(ValueError, match="exactly"):
        validate_payload(train + pairs(30, 1), dev)
    dev[0]["positive"] = train[0]["positive"]
    with pytest.raises(ValueError, match="Repeated positive"):
        validate_payload(train, dev)
