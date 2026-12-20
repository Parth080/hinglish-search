"""Check answer-span presence and obvious numeric drift across the candidate pool."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import psutil

from experiments.pilot.clean_existing_hinglish import pair_key
from experiments.pilot.medical_pilot_run import memory_free_percent
from experiments.pilot.quality_sample import INPUTS, ROOT, candidate
from hinglish_search.text import normalize

NUMBER = re.compile(r'(?<!\w)\d+(?:[.,]\d+)*(?!\w)')


def numbers(text):
    return {v.replace(',', '') for v in NUMBER.findall(text)}


def evidence(row, original):
    flags = []
    if row['kind'] == 'context_qa':
        answers = (original.get('metadata') or {}).get('answer_spans') or []
        present = any(isinstance(a, str) and normalize(a) and normalize(a) in normalize(row['positive'])
                      for a in answers)
        flags.append('answer_span_found' if present else 'answer_span_not_found_or_missing')
    if row['kind'] == 'translation':
        a, b = numbers(row['query']), numbers(row['positive'])
        if a != b:
            flags.append('numeric_tokens_differ')
    return flags


def run(paths, output, check_resources=True):
    if output.exists():
        raise FileExistsError(output)
    if check_resources and (memory_free_percent() < 65 or psutil.cpu_percent(interval=1) > 60):
        raise RuntimeError('Machine too busy to start')
    seen, counts, sources = set(), Counter(), Counter()
    psutil.cpu_percent()
    with output.open('x', encoding='utf-8', buffering=1024 * 1024) as dst:
        for index, path in enumerate(paths):
            with path.open(encoding='utf-8') as src:
                for n, line in enumerate(src, 1):
                    if check_resources and n % 1000 == 0:
                        if memory_free_percent() < 50 or psutil.cpu_percent() > 80:
                            raise RuntimeError('Resource limit reached; output is incomplete')
                    original = json.loads(line)
                    row = candidate(original, index == 0)
                    if row is None:
                        continue
                    key = pair_key(row['query'], row['positive'])
                    if key in seen:
                        continue
                    seen.add(key)
                    flags = evidence(row, original)
                    counts.update(flags)
                    sources[row['source']] += 1
                    dst.write(json.dumps({'pair_id': key.hex(), 'source': row['source'],
                                          'source_id': row['source_id'], 'flags': flags,
                                          'training_approved': False}) + '\n')
    return {'distinct_pairs': len(seen), 'by_source': sources, 'checks': counts,
            'note': 'Answer presence is not proof of answerability. Numeric differences can be '
                    'valid formatting or translation; matching numbers do not prove fidelity.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'full-review-screen-v1/evidence.partial.jsonl')
    args = parser.parse_args()
    summary = run([ROOT / name for name in INPUTS], args.output)
    args.output.rename(args.output.with_name('evidence.jsonl'))
    (args.output.parent / 'evidence-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
