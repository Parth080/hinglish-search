import json

from experiments.pilot.model_review_holds import collect, write_snapshot


def test_only_complete_rejections_are_held(tmp_path):
    issue = {'source': 's', 'source_id': '1', 'model_decision': 'REJECT'}
    passed = {'source': 's', 'source_id': '2', 'model_decision': 'PASS'}
    raw = (json.dumps(issue) + '\n' + json.dumps(passed) + '\n' + '{"source":').encode()
    assert collect(raw) == {('s', '1'): 1}
    source, output = tmp_path / 'in', tmp_path / 'out.jsonl'
    source.write_bytes(raw)
    assert write_snapshot(source, output)['model_flagged_pairs'] == 1
    assert json.loads(output.read_text())['source_id'] == '1'


def test_snapshot_includes_retry_rejections(tmp_path):
    initial, retry, output = (tmp_path / name for name in ('initial', 'retry', 'out.jsonl'))
    initial.write_text(json.dumps({'source': 's', 'source_id': '1', 'model_decision': 'PASS'}) + '\n')
    retry.write_text(json.dumps({'source': 's', 'source_id': '2', 'model_decision': 'REJECT'}) + '\n')
    result = write_snapshot(initial, output, additional=(retry,))
    assert result['source_groups_held'] == 1
    assert json.loads(output.read_text())['source_id'] == '2'


def test_stale_temporary_file_does_not_block_snapshot(tmp_path):
    source, output = tmp_path / 'in', tmp_path / 'out.jsonl'
    source.write_text(json.dumps({'source': 's', 'source_id': '1', 'model_decision': 'REJECT'}) + '\n')
    output.with_suffix('.tmp').write_text('old interrupted write')
    assert write_snapshot(source, output)['source_groups_held'] == 1


def test_qa_uncertainty_can_be_held(tmp_path):
    source, output = tmp_path / 'in', tmp_path / 'out.jsonl'
    source.write_text(json.dumps({'source': 's', 'source_id': '1', 'model_decision': 'UNCERTAIN'}) + '\n')
    assert write_snapshot(source, output, decisions=frozenset({'UNCERTAIN'}))['source_groups_held'] == 1
