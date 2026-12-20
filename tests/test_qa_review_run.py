import json

import pytest

from experiments.pilot.qa_review_run import main, process
from experiments.pilot.translation_review_run import queue_sha256


def test_long_passage_is_unassessed(tmp_path):
    row = {'pair_id': '1', 'source': 's', 'source_id': 'x', 'query': 'q', 'positive': 'p' * 1201}
    output = tmp_path / 'results'
    process(row, output)
    result = json.loads(output.read_text())
    assert result['model_decision'] == 'NOT_ASSESSED_LENGTH'
    assert not result['training_approved'] and not result['factual_verified']


def test_relevance_decision_does_not_approve(monkeypatch, tmp_path):
    row = {'pair_id': '1', 'source': 's', 'source_id': 'x', 'query': 'q', 'positive': 'p'}
    monkeypatch.setattr('experiments.pilot.qa_review_run.judge', lambda *_: {
        'result': {'assessment': 'RELEVANT', 'reason': 'related'}, 'model_digest': 'x', 'monitor': []})
    output = tmp_path / 'results'
    process(row, output)
    result = json.loads(output.read_text())
    assert result['model_decision'] == 'RELEVANT'
    assert not result['training_approved'] and not result['factual_verified']


def test_service_outage_does_not_mark_data_assessed(monkeypatch, tmp_path):
    row = {'pair_id': '1', 'source': 's', 'source_id': 'x', 'query': 'q', 'positive': 'p'}

    def unavailable(*_):
        raise RuntimeError('All connection attempts failed')

    monkeypatch.setattr('experiments.pilot.qa_review_run.judge', unavailable)
    output = tmp_path / 'results'
    with pytest.raises(RuntimeError, match='connection attempts failed'):
        process(row, output)
    assert not output.exists()


def test_retry_only_targets_model_errors(monkeypatch, tmp_path):
    queue = tmp_path / 'queue.jsonl'
    queue.write_text(''.join(json.dumps({'pair_id': i}) + '\n' for i in ('a', 'b')))
    (tmp_path / 'queue-manifest.json').write_text(json.dumps({
        'queue_sha256': queue_sha256(queue), 'kind': 'retrieval'}))
    (tmp_path / 'model-triage.jsonl').write_text(
        json.dumps({'pair_id': 'a', 'model_decision': 'NOT_ASSESSED_MODEL_ERROR'}) + '\n' +
        json.dumps({'pair_id': 'b', 'model_decision': 'RELEVANT'}) + '\n')
    processed = []
    monkeypatch.setattr('experiments.pilot.qa_review_run.process', lambda row, _: processed.append(row['pair_id']))
    monkeypatch.setattr('sys.argv', ['runner', '--retry-errors', '--folder', str(tmp_path)])
    main()
    assert processed == ['a']
