"""Snapshot model-rejected source groups for review, never as final decisions."""

import json
import os
import tempfile
from collections import Counter
from experiments.pilot.quality_sample import ROOT

RESULTS = ROOT / 'full-translation-triage-v1/model-triage.jsonl'
OUTPUT = ROOT / 'model-review-holds-v1.jsonl'


def collect(raw, decisions=frozenset({'REJECT'})):
    # The writer may be appending a batch. Ignore an incomplete final line.
    complete = raw[:raw.rfind(b'\n') + 1] if b'\n' in raw else b''
    counts = Counter()
    for line in complete.splitlines():
        row = json.loads(line)
        if row.get('model_decision') in decisions:
            counts[(row['source'], row['source_id'])] += 1
    return counts


def write_snapshot(results, output, additional=(), decisions=frozenset({'REJECT'})):
    counts = collect(results.read_bytes(), decisions)
    for path in additional:
        if path.exists():
            counts.update(collect(path.read_bytes(), decisions))
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=output.parent,
                                         prefix=output.name + '.', suffix='.tmp', delete=False) as stream:
            temp = stream.name
            for (source, identifier), n in sorted(counts.items()):
                stream.write(json.dumps({'source': source, 'source_id': identifier,
                                         'flags': ['model_flag_needs_review'], 'pairs': n}) + '\n')
        os.replace(temp, output)
    finally:
        if temp is not None and os.path.exists(temp):
            os.unlink(temp)
    return {'source_groups_held': len(counts), 'model_flagged_pairs': sum(counts.values()),
            'note': 'Model flags can be wrong. Passes do not approve anything.'}


if __name__ == '__main__':
    print(json.dumps(write_snapshot(RESULTS, OUTPUT)))
