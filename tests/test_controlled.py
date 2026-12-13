import re
from collections import Counter

import numpy as np
import pytest
from experiments.controlled import analyze, benchmark, neutral

from hinglish_search.schema import Query, read_jsonl


def test_reproducible_facts_and_training_exclusion(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "PROXY_DIR", tmp_path / "proxy")
    output = tmp_path / "results"
    facts = benchmark.build(output)
    assert facts == list(benchmark.generate())
    assert len(facts) == 500
    assert set(Counter(f["intent"] for f in facts).values()) == {20}
    assert set(Counter(f["brand"] for f in facts).values()) == {5}
    assert len({f["brand"] for f in facts}) == 100
    assert len({f["brand"] + answer for f in facts for answer in f["answers"].values()}) == 1500
    for fact in facts:
        for doc in fact["answers"].values():
            assert re.findall(r"\d+", doc) == [str(fact["value"])]
        q = fact["questions"]
        assert all(not re.search(r"\d+", v) for v in q.values())
        assert re.search("[ऀ-ॿ]", q["hi"])
        assert all(q[k].isascii() for k in benchmark.STYLES if k != "hi")
        differences = [
            i for i, (x, y) in enumerate(zip(q["typo"], q["mixed"], strict=True)) if x != y
        ]
        i, j = differences
        assert j == i + 1 and q["typo"][i : j + 1] == q["mixed"][i : j + 1][::-1]
    (guard,) = list((tmp_path / "proxy").rglob("queries.jsonl"))
    queries = read_jsonl(guard, Query)
    assert len({q.text for q in queries}) == 3000
    assert all(q.split == "test" and q.provenance == "llm-pilot" for q in queries)
    assert not list((tmp_path / "proxy").rglob("qrels.jsonl"))


def test_neutral_keeps_document_values_and_intents_matched():
    facts = list(neutral.examples())
    assert len({f["intent"] for f in facts}) == 25
    assert len({f["brand"] for f in facts}) == 5
    for f in facts:
        assert len(f["answers"]) == 4
        assert all(re.findall(r"\d+", v) == ["5"] for v in f["answers"].values())


def test_ranking_combines_language_copies_and_tracks_errors():
    facts = [{"brand": brand, "intent": str(i)} for i, brand in enumerate(["A", "A", "B"])]
    scores = np.zeros((3, 6, 3, 3))
    for i in range(3):
        scores[i, :, i, :] = 0.5
        scores[i, :, i, 1] = 1
    result = analyze.describe(scores, facts)
    assert result["combined"]["mixed"]["first_language"]["hi_doc"] == 1
    assert result["combined"]["en"]["mrr10"] == 1
    modified = scores.copy()
    modified[0, :, 1, 0] = 2
    modified[2, :, 0, 0] = 2
    table = analyze.describe(modified, facts)["combined"]["en"]
    assert table["top1"] == pytest.approx(1 / 3)
    assert table["wrong_brand"] == table["wrong_intent_same_brand"] == 1
    assert table["known_brand_top1"] == pytest.approx(2 / 3)
    assert table["mrr10"] == pytest.approx(2 / 3)
    delta = analyze.compare(scores, modified, facts)
    assert delta["mixed_vs_en"]["delta"] == 0
    assert delta["mixed"]["delta"] == pytest.approx(-2 / 9)
    with pytest.raises(ValueError):
        analyze.ranks(np.full((3, 6, 3), np.nan))
