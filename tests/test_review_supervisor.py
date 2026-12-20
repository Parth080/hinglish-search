import json

import pytest

from experiments.pilot.review_supervisor import read_new_results, verify_complete
from experiments.pilot.translation_review_run import queue_sha256


def test_tails_complete_records_and_waits_for_partial(tmp_path):
    path = tmp_path / 'result.jsonl'
    path.write_text(json.dumps({'pair_id': '1'}) + '\n' + '{"pair_id":')
    seen = set()
    position = read_new_results(path, 0, seen, {'1', '2'})
    assert seen == {'1'}
    with path.open('a') as stream:
        stream.write(' "2"}\n')
    read_new_results(path, position, seen, {'1', '2'})
    assert seen == {'1', '2'}


def test_rejects_duplicate_results(tmp_path):
    path = tmp_path / 'result.jsonl'
    path.write_text((json.dumps({'pair_id': '1'}) + '\n') * 2)
    with pytest.raises(ValueError, match='duplicate'):
        read_new_results(path, 0, set(), {'1'})


def test_complete_check_rejects_missing_results(tmp_path):
    queue = tmp_path / 'queue.jsonl'
    queue.write_text(json.dumps({'pair_id': '1'}) + '\n')
    (tmp_path / 'queue-manifest.json').write_text(json.dumps({'queue_sha256': queue_sha256(queue), 'rows': 1}))
    with pytest.raises(ValueError, match='incomplete'):
        verify_complete(tmp_path)
    (tmp_path / 'model-triage.jsonl').write_text(json.dumps({'pair_id': '1'}) + '\n')
    verify_complete(tmp_path)
