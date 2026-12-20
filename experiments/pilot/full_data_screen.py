"""Screen every distinct candidate locally; screening does not establish quality."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import psutil

from experiments.pilot.audit_triage import screen
from experiments.pilot.clean_existing_hinglish import pair_key
from experiments.pilot.medical_pilot_run import memory_free_percent
from experiments.pilot.quality_sample import INPUTS, ROOT, candidate
from experiments.pilot.source_holds import held_source_ids


def flush(rows, output, counts, flag_counts, folder=ROOT):
    held = set()
    for source in {r['source'] for r in rows}:
        items = [r for r in rows if r['source'] == source]
        held.update((source, ident) for ident in held_source_ids(items, folder))
    for row in rows:
        result = screen(row, (row['source'], row['source_id']) in held)
        counts[row['source']] += 1
        flag_counts.update(result['flags'])
        output.write(json.dumps(result, ensure_ascii=False) + '\n')


def run(paths, destination, folder=ROOT, check_resources=True):
    if destination.exists():
        raise FileExistsError(destination)
    if check_resources and (memory_free_percent() < 65 or psutil.cpu_percent(interval=1) > 60):
        raise RuntimeError('Machine too busy to start')
    hashes = {}
    for path in paths:
        with path.open('rb') as f:
            hashes[str(path)] = hashlib.file_digest(f, 'sha256').hexdigest()
    destination.mkdir(parents=True)
    seen, counts, flags, buffer = set(), Counter(), Counter(), []
    psutil.cpu_percent()
    partial = destination / 'screen.partial.jsonl'
    with partial.open('x', encoding='utf-8', buffering=1024 * 1024) as output:
        for index, path in enumerate(paths):
            with path.open(encoding='utf-8') as source:
                for n, line in enumerate(source, 1):
                    if check_resources and n % 1000 == 0:
                        if memory_free_percent() < 50 or psutil.cpu_percent() > 80:
                            raise RuntimeError('Resource limit reached; output is incomplete')
                    row = candidate(json.loads(line), index == 0)
                    if row is None:
                        continue
                    key = pair_key(row['query'], row['positive'])
                    if key in seen:
                        continue
                    seen.add(key)
                    row['sample_id'] = key.hex()
                    buffer.append(row)
                    if len(buffer) >= 1000:
                        flush(buffer, output, counts, flags, folder)
                        buffer.clear()
        if buffer:
            flush(buffer, output, counts, flags, folder)
    if len(seen) != sum(counts.values()):
        raise ValueError('Unexpected count mismatch')
    partial.rename(destination / 'screen.jsonl')
    summary = {'status': 'automated_screen_only', 'distinct_pairs': len(seen),
               'by_source': counts, 'flag_counts': flags, 'input_sha256': hashes,
               'note': 'Flags may miss errors and include false positives. No semantic, factual, '
                       'language, or training approval is implied.'}
    (destination / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'full-review-screen-v1')
    args = parser.parse_args()
    print(json.dumps(run([ROOT / name for name in INPUTS], args.output), indent=2))


if __name__ == '__main__':
    main()
