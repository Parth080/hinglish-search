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


def test_medical_content_can_occur_outside_medical_sources():
    row = {'sample_id': '3', 'source': 'hinge', 'source_id': 'z',
           'query': 'Is asthma treatment possible?', 'positive': 'A statement about treatment.'}
    assert 'possible_medical_content_needs_review' in screen(row)['flags']


def test_positional_placeholder_is_flagged():
    row = {'sample_id': '4', 'source': 'hinge', 'source_id': 'z',
           'query': 'Open folder %1', 'positive': 'Open folder %1'}
    assert 'possible_placeholder' in screen(row)['flags']
