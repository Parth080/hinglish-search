import json

import pytest

from experiments.pilot.qa_review_run import process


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
