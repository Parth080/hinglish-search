import json

from experiments.pilot.quality_sample import sample


def test_sample_deduplicates_and_is_reproducible(tmp_path):
    old = tmp_path / 'old.jsonl'
    new = tmp_path / 'new.jsonl'
    old.write_text('\n'.join(json.dumps(row) for row in [
        {'source': 'a', 'source_id': '1', 'kind': 'qa', 'question': 'question', 'text': 'answer'},
        {'source': 'a', 'source_id': '2', 'kind': 'qa', 'question': 'Question', 'text': 'answer'},
        {'source': 'a', 'source_id': '3', 'kind': 'context_qa', 'question': 'missing', 'text': 'no passage'},
    ]) + '\n')
    new.write_text(json.dumps({'source': 'b', 'source_id': '4', 'kind': 'translation',
                               'query': 'other', 'positive': 'translation'}) + '\n')
    first, counts = sample([old, new], 1, 'seed')
    second, _ = sample([old, new], 1, 'seed')
    assert first == second
    assert counts == {'a:qa': 1, 'b:translation': 1}
    assert all(row['review_status'] == 'pending' and not row['training_approved'] for row in first)


def test_larger_sample_contains_smaller_sample(tmp_path):
    old = tmp_path / "old.jsonl"
    old.write_text("\n".join(json.dumps({"source": "a", "source_id": str(i), "kind": "qa",
                                      "question": f"question {i}", "text": f"answer {i}"})
                             for i in range(30)) + "\n")
    small, _ = sample([old], 5, "seed")
    large, _ = sample([old], 20, "seed")
    assert {r["sample_id"] for r in small} <= {r["sample_id"] for r in large}
