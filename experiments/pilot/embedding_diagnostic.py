"""Test whether a small local encoder flags known alignment errors; no auto-approval."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil

from experiments.pilot.medical_pilot_run import memory_free_percent

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "data/train/code-clean-v2"
MODEL = ROOT.parent / "models/embeddinggemma-2-int8"
INPUT = FOLDER / "hinge-embedding-diagnostic-input.json"
OUTPUT = FOLDER / "hinge-embedding-diagnostic-output.json"


def worker():
    import numpy as np

    from hinglish_search.serve.encoder import OnnxEncoder, check_files

    rows = json.loads(INPUT.read_text(encoding="utf-8"))
    if len(rows) != 20 or any(len(x["query"]) > 1000 or len(x["positive"]) > 1000 for x in rows):
        raise ValueError("Diagnostic input must contain exactly 20 bounded pairs")
    check_files(MODEL)
    model = OnnxEncoder(MODEL, threads=1)
    queries = model.encode_queries([x["query"] for x in rows])
    docs = model.encode_documents(["Text\n" + x["positive"] for x in rows], batch_size=2)
    similarities = np.sum(queries * docs, axis=1)
    result = [
        {"id": r["id"], "control": r["control"], "cosine": float(score)}
        for r, score in zip(rows, similarities)
    ]
    print(json.dumps(result), flush=True)


def run():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    if memory_free_percent() < 65 or psutil.cpu_percent(interval=1) > 60:
        raise RuntimeError("Machine is too busy to start")
    with httpx.Client(base_url="http://127.0.0.1:11434", timeout=5, trust_env=False) as client:
        response = client.get("/api/ps")
        response.raise_for_status()
        if response.json().get("models"):
            raise RuntimeError("Another local model is loaded")
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    process = subprocess.Popen(
        [sys.executable, "-m", "experiments.pilot.embedding_diagnostic", "--worker"],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    readings, started = [], time.monotonic()
    try:
        while process.poll() is None:
            cpu, free = psutil.cpu_percent(interval=2), memory_free_percent()
            readings.append({"cpu_percent": cpu, "memory_free_percent": free})
            if free < 50 or cpu > 80 or time.monotonic() - started > 120:
                raise RuntimeError("Resource limit or timeout reached")
    except Exception:
        process.kill()
        process.wait(timeout=5)
        raise
    stdout, stderr = process.communicate()
    if process.returncode:
        raise RuntimeError(f"Diagnostic failed: {stderr[-600:]}")
    result = json.loads(stdout)
    if len(result) != 20:
        raise ValueError("Unexpected number of scores")
    if not readings:
        readings.append(
            {"cpu_percent": psutil.cpu_percent(), "memory_free_percent": memory_free_percent()}
        )
    with OUTPUT.open("x", encoding="utf-8") as stream:
        json.dump(
            {"status": "diagnostic_only", "results": result, "monitor": readings}, stream, indent=2
        )
    print(
        "Saved 20 diagnostic scores; peak CPU",
        max(r["cpu_percent"] for r in readings),
        "%, minimum memory-pressure free",
        min(r["memory_free_percent"] for r in readings),
        "%",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    worker() if args.worker else run()
