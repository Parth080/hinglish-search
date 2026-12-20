"""Run a conservative first-pass screen on every audit item; never approve a pair."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from experiments.pilot.clean_collection import PLACEHOLDER, PRIVATE
from experiments.pilot.clean_existing_hinglish import FORMAT_PLACEHOLDER
from experiments.pilot.clean_comi_lingua import MEDICAL_TERMS
from experiments.pilot.context_question_screen import flags as context_flags
from experiments.pilot.source_holds import held_source_ids
from experiments.pilot.source_quality_flags import needs_image

ROOT = Path(__file__).resolve().parents[2] / 'data/train/code-clean-v2'
FOLDER = ROOT / 'quality-sample-v2'
DEVANAGARI = re.compile(r'[\u0900-\u097f]')
LATIN = re.compile(r'[a-zA-Z]')
POSITIONAL_PLACEHOLDER = re.compile(r'%(?:[1-9]\d*|n)(?![a-zA-Z])')
MEDICAL = {'medquad', 'hindi_medical'}
SYNTHETIC = {'hinglish-retrieval-train', 'bitext_banking', 'bitext_support'}
EXTRA_MEDICAL = re.compile(
    r'\b(?:asthma|allerg\w*|patient\w*|vaccin\w*|illness\w*|hospital\w*|'
    r'health\w*|medicine\w*|medical|dosage|therapy|diagnos\w*|treatment\w*)\b'
    r'|इलाज|रोग|बीमारी|दवा|अस्पताल|चिकित्सा', re.I
)


def screen(row, held=False):
    """Flags are incomplete leads for review, not determinations or training decisions."""
    query, positive = row['query'], row['positive']
    issues = []
    if needs_image(query):
        issues.append('may_reference_image')
    issues.extend(context_flags(query))
    if PRIVATE.search(query) or PRIVATE.search(positive):
        issues.append('possible_private_data')
    if any(p.search(text) for p in (PLACEHOLDER, FORMAT_PLACEHOLDER, POSITIONAL_PLACEHOLDER)
           for text in (query, positive)):
        issues.append('possible_placeholder')
    if held:
        issues.append('source_previously_held')
    if row['source'] in MEDICAL:
        issues.append('medical_expert_required')
    elif any(pattern.search(query + ' ' + positive) for pattern in (MEDICAL_TERMS, EXTRA_MEDICAL)):
        issues.append('possible_medical_content_needs_review')
    if row['source'] in SYNTHETIC:
        issues.append('synthetic_claims_unverified')
    if len(positive) > 2000:
        issues.append('long_passage_requires_full_review')
    script = ('mixed_script' if DEVANAGARI.search(query) and LATIN.search(query) else
              'devanagari' if DEVANAGARI.search(query) else
              'latin' if LATIN.search(query) else 'other')
    return {'sample_id': row['sample_id'], 'source': row['source'], 'source_id': row['source_id'],
            'query_script': script, 'flags': sorted(set(issues)),
            'status': 'automated_screen_only', 'meaning_verified': False,
            'factual_verified': False, 'training_approved': False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample', type=Path, default=FOLDER / 'sample.jsonl')
    parser.add_argument('--output', type=Path, default=FOLDER / 'automated-triage.jsonl')
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.sample.read_text(encoding='utf-8').splitlines() if line]
    if not rows or len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('Sample empty or has duplicate IDs')
    # Resolve each source as a group to avoid collisions where IDs repeat across sources.
    held_keys = set()
    for source in {row['source'] for row in rows}:
        source_rows = [row for row in rows if row['source'] == source]
        held_keys.update((source, ident) for ident in held_source_ids(source_rows, ROOT))
    counts = Counter()
    with args.output.open('x', encoding='utf-8') as out:
        for row in rows:
            result = screen(row, (row['source'], row['source_id']) in held_keys)
            counts.update(result['flags'])
            out.write(json.dumps(result, ensure_ascii=False) + '\n')
    print(json.dumps({'screened': len(rows), 'flags': counts,
                      'status': 'automated_screen_only; all require review'}))


if __name__ == '__main__':
    main()
