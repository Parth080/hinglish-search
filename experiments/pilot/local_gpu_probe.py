"""Experimental tiny CPU/GPU probe; GPU inference has not yet been verified."""

import argparse
import json
import multiprocessing as mp
import queue
import subprocess
import time
from pathlib import Path

import httpx
import psutil

from experiments.pilot.medical_pilot_run import memory_free_percent

MODEL = 'qwen3.5:9b'
PROMPT = ('Explain in three short sentences whether these mean the same thing: '
          '"The train leaves at six." and "Train chhe baje nikalti hai."')


def worker(gpu_layers, output):
    try:
        with httpx.Client(base_url='http://127.0.0.1:11434', timeout=120, trust_env=False) as client:
            tags = client.get('/api/tags')
            tags.raise_for_status()
            matches = [m for m in tags.json()['models'] if m['name'] == MODEL]
            if len(matches) != 1 or matches[0].get('remote_host') or matches[0].get('remote_model'):
                raise ValueError('Expected local model unavailable')
            start = time.monotonic()
            response = client.post('/api/chat', json={
                'model': MODEL, 'stream': False, 'think': False, 'keep_alive': 0,
                'options': {'num_ctx': 1024, 'num_predict': 80, 'num_thread': 2,
                            'num_gpu': gpu_layers, 'temperature': 0},
                'messages': [{'role': 'user', 'content': PROMPT}],
            })
            response.raise_for_status()
            data = response.json()
            output.put({'elapsed_seconds': time.monotonic() - start,
                        'digest': matches[0]['digest'], 'reply': data['message']['content'],
                        'eval_count': data.get('eval_count'), 'eval_duration_ns': data.get('eval_duration')})
    except (httpx.HTTPError, ValueError, KeyError, TypeError, OSError) as exc:
        output.put({'error': str(exc)})


def probe(gpu_layers):
    if memory_free_percent() < 75 or psutil.cpu_percent(interval=1) > 60:
        raise RuntimeError('Machine is too busy to start')
    with httpx.Client(base_url='http://127.0.0.1:11434', timeout=5, trust_env=False) as client:
        response = client.get('/api/ps')
        response.raise_for_status()
        if response.json().get('models'):
            raise RuntimeError('Another local model is loaded')
    out = mp.Queue()
    process = mp.Process(target=worker, args=(gpu_layers, out))
    process.start()
    monitor, started = [], time.monotonic()
    try:
        with httpx.Client(base_url='http://127.0.0.1:11434', timeout=5, trust_env=False) as client:
            while process.is_alive():
                cpu, free = psutil.cpu_percent(interval=2), memory_free_percent()
                response = client.get('/api/ps')
                response.raise_for_status()
                model = next((x for x in response.json().get('models', []) if x['name'] == MODEL), {})
                monitor.append({'cpu_percent': cpu, 'memory_free_percent': free,
                                'model_vram_bytes': model.get('size_vram', 0)})
                if free < 55 or cpu > 70 or time.monotonic() - started > 120:
                    raise RuntimeError('Resource limit or timeout reached')
    except BaseException:
        process.terminate()
        process.join(timeout=5)
        subprocess.run(['ollama', 'stop', MODEL], capture_output=True, text=True, timeout=15, check=False)
        raise
    process.join()
    try:
        result = out.get(timeout=5)
    except queue.Empty as exc:
        raise RuntimeError('Model returned no result') from exc
    if 'error' in result:
        raise RuntimeError(result['error'])
    return {**result, 'gpu_layers_requested': gpu_layers, 'monitor': monitor}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-only', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.gpu_only:
        gpu = probe(-1)
        args.output.write_text(json.dumps({'gpu': gpu}, indent=2) + '\n')
        print('Saved GPU probe result.')
        return
    cpu = probe(0)
    for _ in range(12):
        if memory_free_percent() >= 75:
            break
        time.sleep(10)
    else:
        raise RuntimeError('Memory did not recover enough for the GPU probe')
    gpu = probe(-1)
    if cpu['digest'] != gpu['digest']:
        raise ValueError('Model changed between probes')
    args.output.write_text(json.dumps({'cpu': cpu, 'gpu': gpu}, indent=2) + '\n')
    print('Saved CPU and GPU probe results.')


if __name__ == '__main__':
    main()
