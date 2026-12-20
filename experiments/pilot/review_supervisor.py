"""Continue the authorized local triage serially; never approve data."""

import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil

from experiments.pilot.quality_sample import ROOT
from experiments.pilot.translation_review_run import load_completed, queue_sha256

TRANSLATIONS = ROOT / 'full-translation-triage-v1'
RETRIEVAL = ROOT / 'full-retrieval-triage-v1'


def load_queue(folder):
    manifest = json.loads((folder / 'queue-manifest.json').read_text())
    path = folder / 'queue.jsonl'
    if queue_sha256(path) != manifest['queue_sha256']:
        raise ValueError('Queue changed')
    ids = {row['pair_id'] for row in map(json.loads, path.open(encoding='utf-8'))}
    if len(ids) != manifest['rows']:
        raise ValueError('Queue IDs missing or duplicated')
    return ids


def read_new_results(path, position, seen, expected):
    if not path.exists():
        return position
    with path.open(encoding='utf-8') as stream:
        stream.seek(position)
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line or not line.endswith('\n'):
                return start
            identifier = json.loads(line)['pair_id']
            if identifier not in expected or identifier in seen:
                raise ValueError('Unexpected or duplicate result')
            seen.add(identifier)


def verify_complete(folder):
    if load_completed(folder / 'model-triage.jsonl') != load_queue(folder):
        raise ValueError('Question-passage triage is incomplete or contains unexpected IDs')


def owned_translation(pid, cwd):
    try:
        process = psutil.Process(pid)
        args = process.cmdline()
        return (process.is_running() and process.cwd() == str(cwd) and
                'experiments.pilot.translation_review_run' in args and 'run' in args)
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--translation-pid', type=int, required=True)
    args = parser.parse_args()
    cwd = Path.cwd()
    if not owned_translation(args.translation_pid, cwd):
        raise RuntimeError('Expected translation process not found')
    # A second supervisor could otherwise start a competing model.
    with (TRANSLATIONS / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        expected = load_queue(TRANSLATIONS)
        seen, position, pid, restarts = set(), 0, args.translation_pid, 0
        result = TRANSLATIONS / 'model-triage.jsonl'
        with (TRANSLATIONS / 'supervisor.log').open('a', encoding='utf-8') as log:
            while True:
                position = read_new_results(result, position, seen, expected)
                if seen == expected:
                    break
                if not owned_translation(pid, cwd):
                    if restarts >= 3:
                        raise RuntimeError('Translation job repeatedly stopped; manual intervention required')
                    child = subprocess.Popen([sys.executable, '-m', 'experiments.pilot.translation_review_run', 'run'],
                                             stdout=log, stderr=subprocess.STDOUT, cwd=cwd)
                    pid = child.pid
                    restarts += 1
                time.sleep(30)
            # Wait for the previous runner to finish checkpointing and unload the model.
            while owned_translation(pid, cwd):
                time.sleep(5)
            retry = subprocess.run([sys.executable, '-m', 'experiments.pilot.translation_review_run', 'retry-errors'],
                                   stdout=log, stderr=subprocess.STDOUT, cwd=cwd)
            if retry.returncode:
                raise RuntimeError('Translation retry stopped; QA not started')
            qa = subprocess.run([sys.executable, '-m', 'experiments.pilot.qa_review_run'],
                                stdout=log, stderr=subprocess.STDOUT, cwd=cwd)
            if qa.returncode:
                raise RuntimeError('Question-passage triage stopped')
            qa_retry = subprocess.run([sys.executable, '-m', 'experiments.pilot.qa_review_run', '--retry-errors'],
                                      stdout=log, stderr=subprocess.STDOUT, cwd=cwd)
            if qa_retry.returncode:
                raise RuntimeError('Question-passage retry stopped')
            verify_complete(RETRIEVAL)
            (TRANSLATIONS / 'needs-independent-review.json').write_text(json.dumps({
                'status': 'model_triage_only', 'training_approved': False,
                'note': 'Medical, factual, semantic, unassessed and model outputs require independent review.'
            }, indent=2) + '\n')


if __name__ == '__main__':
    main()
