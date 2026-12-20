import json

from experiments.pilot.full_data_screen import run


def test_screens_and_deduplicates_without_approval(tmp_path):
    old, new = tmp_path / 'old.jsonl', tmp_path / 'new.jsonl'
    old.write_text(json.dumps({'source': 'hindi_medical', 'source_id': '1', 'kind': 'qa',
                               'question': 'What is shown in the image?', 'text': 'Answer'}) + '\n')
    new.write_text(json.dumps({'source': 'other', 'source_id': '2', 'kind': 'qa',
                               'query': 'What is shown in the image?', 'positive': 'Answer'}) + '\n')
    out = tmp_path / 'out'
    result = run([old, new], out, folder=tmp_path, check_resources=False)
    assert result['distinct_pairs'] == 1
    row = json.loads((out / 'screen.jsonl').read_text())
    assert 'may_reference_image' in row['flags']
    assert 'medical_expert_required' in row['flags']
    assert not row['training_approved'] and not row['meaning_verified']
    assert not (out / 'screen.partial.jsonl').exists()
