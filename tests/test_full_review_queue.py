import json

import pytest

from experiments.pilot.full_review_queue import merge


def test_merge_does_not_approve_answer_presence(tmp_path):
    left, right, output = (tmp_path / x for x in ('left', 'right', 'out'))
    left.write_text(json.dumps({'sample_id': '1', 'source': 's', 'source_id': 'x', 'flags': []}) + '\n')
    right.write_text(json.dumps({'pair_id': '1', 'source': 's', 'source_id': 'x', 'flags': ['answer_span_found']}) + '\n')
    result = merge(left, right, output)
    row = json.loads(output.read_text())
    assert result['total'] == 1 and row['semantic_review'] == 'pending'
    assert not row['training_approved']


def test_merge_rejects_mismatched_rows(tmp_path):
    left, right, output = (tmp_path / x for x in ('left', 'right', 'out'))
    left.write_text(json.dumps({'sample_id': '1', 'source': 's', 'source_id': 'x', 'flags': []}) + '\n')
    right.write_text(json.dumps({'pair_id': '2', 'source': 's', 'source_id': 'x', 'flags': []}) + '\n')
    with pytest.raises(ValueError, match='do not match'):
        merge(left, right, output)
