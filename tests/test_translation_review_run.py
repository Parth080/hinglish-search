import json

import pytest

from experiments.pilot.translation_review_run import append_results, load_completed, queue_sha256, run_batch


def test_long_pair_remains_unassessed_without_model(tmp_path):
    output = tmp_path / 'out.jsonl'
    rows = [{'pair_id': 'a', 'source': 's', 'source_id': '1', 'query': 'x' * 301, 'positive': 'y'}]
    assert run_batch(rows, output) == 1
    result = json.loads(output.read_text())
    assert result['model_decision'] == 'NOT_ASSESSED_LENGTH'
    assert not result['training_approved']
    assert load_completed(output) == {'a'}


def test_duplicate_checkpoint_fails_closed(tmp_path):
    path = tmp_path / 'out.jsonl'
    append_results(path, [{'pair_id': 'a'}, {'pair_id': 'a'}])
    with pytest.raises(ValueError, match='Repeated'):
        load_completed(path)


def test_queue_hash_changes_with_data(tmp_path):
    path = tmp_path / 'queue'
    path.write_text('first')
    before = queue_sha256(path)
    path.write_text('second')
    assert queue_sha256(path) != before
