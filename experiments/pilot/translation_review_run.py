"""Resource-limited, resumable local translation triage; judgments never approve data."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

from experiments.pilot.clean_existing_hinglish import pair_key
from experiments.pilot.medical_pilot_run import memory_free_percent
from experiments.pilot.model_review_holds import write_snapshot
from experiments.pilot.quality_sample import INPUTS, ROOT, candidate

FOLDER = ROOT / 'full-translation-triage-v1'


class LocalBusy(RuntimeError):
    """Temporary machine load or another active model requires a pause."""


def queue_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def build_queue(paths, output, kind='translation', check_resources=True):
    if output.exists():
        raise FileExistsError(output)
    if kind not in {'translation', 'retrieval'}:
        raise ValueError('Unknown queue kind')
    if check_resources and (memory_free_percent() < 65 or psutil.cpu_percent(interval=1) > 60):
        raise RuntimeError('Machine too busy to start')
    seen, count = set(), 0
    with output.open('x', encoding='utf-8', buffering=1024 * 1024) as out:
        for index, path in enumerate(paths):
            with path.open(encoding='utf-8') as stream:
                for line_number, line in enumerate(stream, 1):
                    if check_resources and line_number % 1000 == 0 and (memory_free_percent() < 50 or psutil.cpu_percent() > 80):
                        raise RuntimeError('Resource limit reached; queue is incomplete')
                    row = candidate(json.loads(line), index == 0)
                    if row is None:
                        continue
                    key = pair_key(row['query'], row['positive'])
                    if key in seen:
                        continue
                    seen.add(key)
                    if (row['kind'] == 'translation') != (kind == 'translation'):
                        continue
                    out.write(json.dumps({'pair_id': key.hex(), **row}, ensure_ascii=False) + '\n')
                    count += 1
    return count


def load_completed(path):
    if not path.exists():
        return set()
    seen = set()
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['pair_id'] in seen:
                raise ValueError('Repeated pair in checkpoint')
            seen.add(row['pair_id'])
    return seen


def append_results(path, records):
    with path.open('a', encoding='utf-8') as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def run_batch(batch, results_path):
    eligible = [r for r in batch if len(r['query']) <= 300 and len(r['positive']) <= 300]
    too_long = [r for r in batch if r not in eligible]
    records = [{'pair_id': r['pair_id'], 'source': r['source'], 'source_id': r['source_id'],
                'model_decision': 'NOT_ASSESSED_LENGTH', 'training_approved': False,
                'status': 'needs_independent_review'} for r in too_long]
    if eligible:
        with tempfile.TemporaryDirectory(prefix='hinglish-local-review-') as tmp:
            path = Path(tmp)
            inputs = [{'source_id': r['pair_id'], 'source': r['source'],
                       'question': r['positive'], 'rewrite': r['query']} for r in eligible]
            (path / 'input.json').write_text(json.dumps(inputs, ensure_ascii=False))
            cmd = [sys.executable, '-m', 'experiments.pilot.medical_pilot_run', '--model', 'qwen3.5:9b',
                   '--mode', 'judge', '--input', str(path / 'input.json'),
                   '--output', str(path / 'output.json')]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            if proc.returncode:
                message = (proc.stderr + proc.stdout)[-1200:]
                # Stop rather than compete with other work or a loaded model.
                if any(x in message for x in ('busy', 'Resource limit', 'model is loaded')):
                    raise LocalBusy('Local resource guard paused the run')
                if any(x in message for x in ('Operation not permitted', 'ConnectError',
                                               'Connection refused', 'All connection attempts failed',
                                               'Local model unavailable')):
                    raise RuntimeError('Local model service is unavailable: ' + message[-400:])
                records.extend({'pair_id': r['pair_id'], 'source': r['source'], 'source_id': r['source_id'],
                                'model_decision': 'NOT_ASSESSED_MODEL_ERROR', 'training_approved': False,
                                'status': 'needs_independent_review'} for r in eligible)
            else:
                result = json.loads((path / 'output.json').read_text())
                scores = {r['id']: r for r in result['questions']}
                if set(scores) != {r['pair_id'] for r in eligible}:
                    raise ValueError('Model output does not match input')
                for row in eligible:
                    score = scores[row['pair_id']]
                    records.append({'pair_id': row['pair_id'], 'source': row['source'],
                                    'source_id': row['source_id'], 'model_decision': score['hinglish'],
                                    'reason': score['reason'], 'model_digest': result['digest'],
                                    'training_approved': False, 'status': 'needs_independent_review',
                                    'monitor': result['monitor']})
    append_results(results_path, records)
    return len(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('build', 'run', 'retry-errors'))
    parser.add_argument('--folder', type=Path, default=FOLDER)
    parser.add_argument('--kind', choices=('translation', 'retrieval'), default='translation')
    parser.add_argument('--max-batches', type=int, default=0, help='0 means no batch limit')
    args = parser.parse_args()
    if args.action == 'build':
        args.folder.mkdir(parents=True, exist_ok=True)
        queue = args.folder / 'queue.jsonl'
        n = build_queue([ROOT / name for name in INPUTS], queue, args.kind)
        (args.folder / 'queue-manifest.json').write_text(json.dumps(
            {'queue_sha256': queue_sha256(queue), 'rows': n, 'kind': args.kind}, indent=2) + '\n')
        print('Prepared', n, 'unapproved', args.kind, 'pairs', flush=True)
        return
    manifest = json.loads((args.folder / 'queue-manifest.json').read_text())
    if manifest.get('kind', 'translation') != 'translation':
        raise ValueError('Translation model cannot judge a retrieval queue')
    if queue_sha256(args.folder / 'queue.jsonl') != manifest['queue_sha256']:
        raise ValueError('Translation queue changed since it was created')
    initial_results = args.folder / 'model-triage.jsonl'
    retry_ids = None
    if args.action == 'retry-errors':
        with initial_results.open(encoding='utf-8') as stream:
            retry_ids = {r['pair_id'] for r in map(json.loads, stream)
                         if r['model_decision'] == 'NOT_ASSESSED_MODEL_ERROR'}
        results = args.folder / 'model-triage-retry.jsonl'
    else:
        results = initial_results
    complete = load_completed(results)
    batch_size = 1 if args.action == 'retry-errors' else 4
    def update_holds():
        if args.folder.resolve() == FOLDER.resolve() and initial_results.exists():
            write_snapshot(initial_results, ROOT / 'model-review-holds-v1.jsonl',
                           additional=(args.folder / 'model-triage-retry.jsonl',))

    update_holds()
    batch, count, batches = [], 0, 0
    with (args.folder / 'queue.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['pair_id'] in complete or (retry_ids is not None and row['pair_id'] not in retry_ids):
                continue
            batch.append(row)
            if len(batch) < batch_size:
                continue
            count += run_when_available(batch, results)
            batches += 1
            if batches % 10 == 0:
                print('New pairs screened:', count, flush=True)
            if batches % 100 == 0:
                update_holds()
            batch = []
            if args.max_batches and batches >= args.max_batches:
                break
        else:
            if batch:
                count += run_when_available(batch, results)
    update_holds()
    print('New pairs screened:', count, '; judgments require review', flush=True)


def run_when_available(batch, results):
    while True:
        try:
            return run_batch(batch, results)
        except LocalBusy:
            print('Machine busy; pausing before retry.', flush=True)
            time.sleep(30)


if __name__ == '__main__':
    main()
