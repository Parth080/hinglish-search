"""Download the pinned GPU-compatible Ollama model locally, with rate limits."""

import hashlib
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data/external/candidates/modal-qwen-model"
REGISTRY = "https://registry.ollama.ai/v2/library/qwen3.5"
TAG = "9b-q4_K_M"
DIGEST = "56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90"
RATE = 8 * 1024 * 1024


def download_blob(blob):
    digest = blob["digest"].removeprefix("sha256:")
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid blob digest")
    dest = ROOT / "blobs" / f"sha256-{digest}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        with dest.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest or dest.stat().st_size != blob["size"]:
            raise ValueError("Existing blob has wrong digest or size")
        return
    temp = dest.with_suffix(".part")
    total, started, last_print = 0, time.monotonic(), time.monotonic()
    h = hashlib.sha256()
    with urllib.request.urlopen(f"{REGISTRY}/blobs/sha256:{digest}", timeout=60) as response:
        with temp.open("wb") as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
                h.update(chunk)
                total += len(chunk)
                now = time.monotonic()
                if now - last_print >= 30:
                    print(
                        f"Downloaded {total / 1e9:.2f} of {blob['size'] / 1e9:.2f} GB", flush=True
                    )
                    last_print = now
                delay = total / RATE - (time.monotonic() - started)
                if delay > 0:
                    time.sleep(delay)
    if total != blob["size"] or h.hexdigest() != digest:
        raise ValueError("Downloaded blob failed size or digest verification")
    temp.replace(dest)


def main():
    request = urllib.request.Request(
        f"{REGISTRY}/manifests/{TAG}",
        headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        manifest_bytes = response.read()
    if hashlib.sha256(manifest_bytes).hexdigest() != DIGEST:
        raise ValueError("Model manifest digest changed")
    manifest = json.loads(manifest_bytes)
    for blob in [manifest["config"], *manifest["layers"]]:
        download_blob(blob)
    dest = ROOT / "manifests/registry.ollama.ai/library/qwen3.5" / TAG
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(manifest_bytes)
    print("Model staged and verified locally", flush=True)


if __name__ == "__main__":
    main()
