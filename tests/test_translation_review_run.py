import json

import pytest

from experiments.pilot.translation_review_run import LocalBusy, append_results, build_queue, load_completed, main, queue_sha256, run_batch, run_when_available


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


def test_retrieval_queue_keeps_tasks_separate(tmp_path):
    source = tmp_path / 'old.jsonl'
    rows = [{'source': 'a', 'source_id': '1', 'kind': 'qa', 'question': 'q', 'text': 'a'},
            {'source': 'b', 'source_id': '2', 'kind': 'translation', 'question': 'x', 'text': 'y'}]
    source.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    output = tmp_path / 'queue.jsonl'
    assert build_queue([source], output, kind='retrieval', check_resources=False) == 1
    assert json.loads(output.read_text())['kind'] == 'qa'


def test_busy_batches_are_retried_without_losing_data(monkeypatch, tmp_path):
    calls = []

    def fake_batch(batch, output):
        calls.append(batch)
        if len(calls) == 1:
            raise LocalBusy('busy')
        return len(batch)

    monkeypatch.setattr('experiments.pilot.translation_review_run.run_batch', fake_batch)
    monkeypatch.setattr('experiments.pilot.translation_review_run.time.sleep', lambda _: None)
    assert run_when_available([{'pair_id': 'a'}], tmp_path / 'out') == 1
    assert len(calls) == 2


def test_retry_only_targets_unassessed_model_errors(monkeypatch, tmp_path):
    queue = tmp_path / 'queue.jsonl'
    queue.write_text(''.join(json.dumps({'pair_id': i}) + '\n' for i in ('a', 'b', 'c')))
    (tmp_path / 'queue-manifest.json').write_text(json.dumps({'queue_sha256': queue_sha256(queue)}))
    (tmp_path / 'model-triage.jsonl').write_text(
        json.dumps({'pair_id': 'a', 'model_decision': 'NOT_ASSESSED_MODEL_ERROR'}) + '\n' +
        json.dumps({'pair_id': 'b', 'model_decision': 'PASS'}) + '\n' +
        json.dumps({'pair_id': 'c', 'model_decision': 'NOT_ASSESSED_MODEL_ERROR'}) + '\n'
    )
    batches = []
    monkeypatch.setattr('experiments.pilot.translation_review_run.run_when_available',
                        lambda batch, _: batches.append(batch[:]) or len(batch))
    monkeypatch.setattr('sys.argv', ['runner', 'retry-errors', '--folder', str(tmp_path)])
    main()
    assert [[row['pair_id'] for row in batch] for batch in batches] == [['a'], ['c']]
