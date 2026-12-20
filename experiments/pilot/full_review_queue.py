"""Merge full-pool checks into a local queue without approving any data."""

import argparse
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from experiments.pilot.quality_sample import ROOT

BASE = ROOT / 'full-review-screen-v1'
HIGH = {'medical_expert_required', 'possible_medical_content_needs_review',
        'source_previously_held', 'may_reference_image', 'numeric_tokens_differ',
        'possible_private_data', 'possible_placeholder'}


def merge(screen_path, evidence_path, output):
    counts, reasons = Counter(), Counter()
    with screen_path.open(encoding='utf-8') as left, evidence_path.open(encoding='utf-8') as right, output.open('x', encoding='utf-8') as out:
        for a, b in zip_longest(left, right):
            if a is None or b is None:
                raise ValueError('Screen outputs have different lengths')
            screen, evidence = json.loads(a), json.loads(b)
            if screen['sample_id'] != evidence['pair_id'] or screen['source'] != evidence['source'] or screen['source_id'] != evidence['source_id']:
                raise ValueError('Screen outputs do not match')
            flags = sorted(set(screen['flags'] + evidence['flags']))
            # An exact answer span is only evidence, never an acceptance decision.
            priority = 'high' if HIGH.intersection(flags) else 'standard'
            row = {'pair_id': evidence['pair_id'], 'source': screen['source'],
                   'source_id': screen['source_id'], 'priority': priority, 'flags': flags,
                   'semantic_review': 'pending', 'factual_review': 'pending',
                   'training_approved': False}
            counts[priority] += 1
            reasons.update(flags)
            out.write(json.dumps(row) + '\n')
    return {'total': sum(counts.values()), 'priority': counts, 'flags': reasons,
            'note': 'Every pair remains pending; flags are heuristics, not proof.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=BASE / 'review-queue.jsonl')
    args = parser.parse_args()
    summary = merge(BASE / 'screen.jsonl', BASE / 'evidence.jsonl', args.output)
    (BASE / 'review-queue-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
