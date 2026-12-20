from experiments.pilot.full_evidence_screen import evidence


def test_answer_span_presence_is_only_evidence():
    row = {'kind': 'context_qa', 'query': 'How?', 'positive': 'It took four days.'}
    assert evidence(row, {'metadata': {'answer_spans': ['four days']}}) == ['answer_span_found']
    assert evidence(row, {'metadata': {'answer_spans': ['five days']}}) == ['answer_span_not_found_or_missing']


def test_number_difference_is_flag_not_approval():
    row = {'kind': 'translation', 'query': 'There were 1,000 people', 'positive': 'There were 1000 people'}
    assert evidence(row, {}) == []
    row['positive'] = 'There were 100 people'
    assert evidence(row, {}) == ['numeric_tokens_differ']
