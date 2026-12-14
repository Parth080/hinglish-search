import hashlib
from contextlib import contextmanager
from dataclasses import replace

import httpx
import pytest
from experiments.pilot import sources

CSV = (
    b"instruction,intent,response,category\n"
    b'"Order, please",order,"A\nB",sales\n'
    b'"order, PLEASE",cancel,C,sales\n'
    b"Missing,order,,sales\n"
)
SAMPLE = sources.Source("repo", "file.csv", hashlib.sha256(CSV).hexdigest(), 3)


def mock_download(monkeypatch, body):
    @contextmanager
    def stream(method, url, **kwargs):
        assert method == "GET" and url == SAMPLE.url
        yield httpx.Response(200, request=httpx.Request(method, url), content=body)

    monkeypatch.setattr(sources.httpx, "stream", stream)


def test_csv_integrity_and_profile(tmp_path, monkeypatch):
    mock_download(monkeypatch, CSV)
    report = sources.inspect(SAMPLE, tmp_path, download=True)
    assert report["rows"] == 3
    assert (
        report["distinct_questions"]
        == report["missing_fields"]
        == report["conflicting_intents"]
        == 1
    )
    assert report["by_intent"] == {"order": 1, "cancel": 1}
    assert sources.inspect(SAMPLE, tmp_path) == report
    with pytest.raises(ValueError, match="number"):
        sources.inspect(replace(SAMPLE, rows=4), tmp_path)
    file = tmp_path / SAMPLE.filename
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        sources.inspect(SAMPLE, tmp_path, download=True)
    assert file.read_bytes() == b"changed"


@pytest.mark.parametrize("body,limit,reason", [(b"bad", 30, "fingerprint"), (CSV, 12, "size")])
def test_bad_download_leaves_no_data(tmp_path, monkeypatch, body, limit, reason):
    mock_download(monkeypatch, body)
    monkeypatch.setattr(sources, "MAX_BYTES", limit)
    with pytest.raises(ValueError, match=reason):
        sources.inspect(SAMPLE, tmp_path, download=True)
    assert not list(tmp_path.iterdir())


def test_offline_default(tmp_path):
    with pytest.raises(FileNotFoundError):
        sources.inspect(SAMPLE, tmp_path)


def test_pins():
    assert sum(s.rows for s in sources.SOURCES.values()) == 52417
    for source in sources.SOURCES.values():
        assert len(bytes.fromhex(source.digest)) == 32
        assert source.url.startswith("https://huggingface.co/datasets/bitext/")
