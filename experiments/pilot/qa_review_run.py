"""Resumable, resource-limited relevance triage; never approves or fact-checks."""

import argparse
import json
import time
from pathlib import Path

import httpx

from experiments.pilot.qa_model_judge import judge
from experiments.pilot.model_review_holds import write_snapshot
from experiments.pilot.quality_sample import ROOT
from experiments.pilot.translation_review_run import append_results, load_completed, queue_sha256

FOLDER = ROOT / 'full-retrieval-triage-v1'


def process(row, out):
    base = {'pair_id': row['pair_id'], 'source': row['source'], 'source_id': row['source_id'],
            'training_approved': False, 'factual_verified': False, 'status': 'needs_independent_review'}
    if len(row['query']) > 500 or len(row['positive']) > 1200:
        append_results(out, [{**base, 'model_decision': 'NOT_ASSESSED_LENGTH'}])
        return
    while True:
        try:
            result = judge(row['query'], row['positive'])
            append_results(out, [{**base, 'model_decision': result['result']['assessment'],
                                  'reason': result['result']['reason'],
                                  'model_digest': result['model_digest'], 'monitor': result['monitor']}])
            return
        except RuntimeError as exc:
            message = str(exc)
            if any(value in message for value in ('busy', 'model is loaded', 'Resource limit')):
                print('Machine busy; pausing before retry.', flush=True)
                time.sleep(30)
                continue
            if any(value in message for value in ('Local model unavailable', 'Connection refused',
                                                   'ConnectError', 'All connection attempts failed',
                                                   'Operation not permitted')):
                raise
            append_results(out, [{**base, 'model_decision': 'NOT_ASSESSED_MODEL_ERROR'}])
            return
        except httpx.HTTPError:
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, default=FOLDER)
    parser.add_argument('--max-pairs', type=int, default=0)
    parser.add_argument('--retry-errors', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((args.folder / 'queue-manifest.json').read_text())
    if manifest.get('kind') != 'retrieval' or queue_sha256(args.folder / 'queue.jsonl') != manifest['queue_sha256']:
        raise ValueError('Unexpected or changed retrieval queue')
    initial = args.folder / 'model-triage.jsonl'
    retry_ids = None
    if args.retry_errors:
        with initial.open(encoding='utf-8') as stream:
            retry_ids = {r['pair_id'] for r in map(json.loads, stream)
                         if r['model_decision'] == 'NOT_ASSESSED_MODEL_ERROR'}
        output = args.folder / 'model-triage-retry.jsonl'
    else:
        output = initial
    done = load_completed(output)
    def update_holds():
        if args.folder.resolve() == FOLDER.resolve() and initial.exists():
            write_snapshot(initial, ROOT / 'qa-model-holds-v1.jsonl',
                           additional=(args.folder / 'model-triage-retry.jsonl',),
                           decisions=frozenset({'NOT_RELEVANT', 'UNCERTAIN',
                                                'NOT_ASSESSED_LENGTH', 'NOT_ASSESSED_MODEL_ERROR'}))

    update_holds()
    count = 0
    with (args.folder / 'queue.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['pair_id'] in done or (retry_ids is not None and row['pair_id'] not in retry_ids):
                continue
            process(row, output)
            count += 1
            if count % 10 == 0:
                print('New pairs screened:', count, flush=True)
            if count % 5000 == 0:
                update_holds()
            if args.max_pairs and count >= args.max_pairs:
                break
    update_holds()
    print('New pairs screened:', count, '; all require independent review', flush=True)


if __name__ == '__main__':
    main()
