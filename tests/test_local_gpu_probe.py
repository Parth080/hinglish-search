import json

import pytest

from experiments.pilot.local_gpu_probe import main, probe


def test_probe_does_not_start_when_memory_is_busy(monkeypatch):
    monkeypatch.setattr('experiments.pilot.local_gpu_probe.memory_free_percent', lambda: 74)
    with pytest.raises(RuntimeError, match='too busy'):
        probe(-1)


def test_gpu_only_requests_one_gpu_probe(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr('experiments.pilot.local_gpu_probe.probe', lambda value: calls.append(value) or {'monitor': []})
    output = tmp_path / 'probe.json'
    monkeypatch.setattr('sys.argv', ['probe', '--gpu-only', '--output', str(output)])
    main()
    assert calls == [-1]
    assert 'gpu' in json.loads(output.read_text())
