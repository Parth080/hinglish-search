"""Experimental, not yet calibrated local relevance flagger; no training approval."""

import json
import multiprocessing as mp
import queue
import subprocess
import time

import httpx
import psutil

from experiments.pilot.medical_pilot_run import memory_free_percent

MODEL = 'qwen3.5:9b'


def validate(result):
    if result.get('assessment') not in {'RELEVANT', 'NOT_RELEVANT', 'UNCERTAIN'}:
        raise ValueError('Unexpected assessment')
    if not isinstance(result.get('reason'), str) or not result['reason'].strip():
        raise ValueError('Missing reason')
    return result


def worker(question, passage, out):
    try:
        with httpx.Client(base_url='http://127.0.0.1:11434', timeout=180, trust_env=False) as client:
            tags = client.get('/api/tags')
            tags.raise_for_status()
            models = [m for m in tags.json()['models'] if m['name'] == MODEL]
            if len(models) != 1 or models[0].get('remote_host') or models[0].get('remote_model'):
                raise ValueError('Local model unavailable')
            prompt = ('Check whether the supplied passage explicitly supports an answer to the exact '
                      'query, including all people, dates, quantities, scope, and other qualifiers. '
                      'A passage about the same topic is not enough. Do not infer missing facts, '
                      'use outside knowledge, or verify medical correctness. If a subject is missing, '
                      'the passage only answers a narrower question, or the evidence is unclear, '
                      'choose UNCERTAIN or NOT_RELEVANT. Return a JSON object with assessment '
                      'RELEVANT, NOT_RELEVANT, or UNCERTAIN, and a brief reason.\n' +
                      json.dumps({'query': question, 'passage': passage}, ensure_ascii=False))
            response = client.post('/api/chat', json={'model': MODEL, 'stream': False, 'think': False,
                'keep_alive': 0, 'format': 'json', 'options': {'num_ctx': 2048, 'num_predict': 220,
                'num_thread': 2, 'num_gpu': 0, 'temperature': 0},
                'messages': [{'role': 'user', 'content': prompt}]})
            response.raise_for_status()
            data = response.json()
            result = validate(json.loads(data['message']['content']))
            # Refuse to treat a full context window as evidence that input was not truncated.
            if data.get('prompt_eval_count', 2048) >= 2048:
                raise ValueError('Prompt may have been truncated')
            out.put({'result': result, 'model_digest': models[0]['digest']})
    except (httpx.HTTPError, ValueError, KeyError, TypeError, OSError) as exc:
        out.put({'error': str(exc)})


def judge(question, passage):
    if not question or not passage or len(question) > 500 or len(passage) > 1200:
        raise ValueError('Input outside conservative length limit')
    if memory_free_percent() < 65 or psutil.cpu_percent(interval=1) > 60:
        raise RuntimeError('Machine too busy')
    with httpx.Client(base_url='http://127.0.0.1:11434', timeout=5, trust_env=False) as client:
        active = client.get('/api/ps')
        active.raise_for_status()
        if active.json().get('models'):
            raise RuntimeError('Another local model is loaded')
    output = mp.Queue()
    process = mp.Process(target=worker, args=(question, passage, output))
    process.start()
    monitor, started = [], time.monotonic()
    try:
        while process.is_alive():
            cpu, free = psutil.cpu_percent(interval=2), memory_free_percent()
            monitor.append({'cpu_percent': cpu, 'memory_free_percent': free})
            if free < 50 or cpu > 80 or time.monotonic() - started > 180:
                raise RuntimeError('Resource limit or timeout reached')
    except BaseException:
        process.terminate()
        process.join(timeout=5)
        subprocess.run(['ollama', 'stop', MODEL], capture_output=True, text=True, timeout=15, check=False)
        raise
    process.join()
    try:
        response = output.get(timeout=5)
    except queue.Empty as exc:
        raise RuntimeError('Model returned no result') from exc
    if 'error' in response:
        raise RuntimeError(response['error'])
    return {**response, 'monitor': monitor, 'status': 'needs_independent_review',
            'training_approved': False, 'factual_verified': False}
