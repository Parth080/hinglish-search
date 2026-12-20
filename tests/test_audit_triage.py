from experiments.pilot.audit_triage import screen


def test_flags_are_not_approval_and_medical_needs_expert():
    row = {'sample_id': '1', 'source': 'hindi_medical', 'source_id': 'x',
           'query': 'What is shown in the image?', 'positive': 'An answer.'}
    result = screen(row, held=True)
    assert {'may_reference_image', 'medical_expert_required', 'source_previously_held'} <= set(result['flags'])
    assert not result['meaning_verified'] and not result['factual_verified']
    assert not result['training_approved']


def test_script_is_not_language_classification():
    row = {'sample_id': '2', 'source': 'hinge', 'source_id': 'y',
           'query': 'kya hai', 'positive': 'what is it'}
    result = screen(row)
    assert result['query_script'] == 'latin'
    assert result['status'] == 'automated_screen_only'
