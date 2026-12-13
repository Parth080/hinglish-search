"""Measure query encoding latency on this machine, one query at a time.

Run ``python -m hinglish_search.serve.latency MODEL_DIR QUERIES_JSONL``.

A number here describes the machine it was measured on and nothing else, so the
report always names the CPU, and it never presents a figure as typical. All the
evidence so far comes from ARM. DECISIONS.md requires a measurement on x86 before
any latency is quoted, so until then the report says x86 is unmeasured.

One run is not enough on a busy machine. With other work running, three runs of one
model gave p50 of 14.6, 22.2 and 14.6 ms at one thread, and the load average did not
explain the slow one. Quote a number only from a quiet machine, after repeating it.

The timed span is the full ``encode_queries`` call: prompt, tokenizing, inference
and normalizing. Searching the document matrix is not included.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from hinglish_search.schema import Query, read_jsonl
from hinglish_search.serve.encoder import MODEL_NAME, OnnxEncoder, read_manifest

THREAD_COUNTS = (1, 4)
REPEATS = 3
WARMUP_QUERIES = 5  # the first runs allocate buffers and would inflate p95
X86_MACHINES = ("x86_64", "amd64")

MACHINE_ONLY_NOTE = "These numbers describe this machine only."
X86_UNMEASURED_NOTE = (
    "x86 is unmeasured. All latency evidence so far is ARM, "
    "so do not quote these numbers as CPU latency in general."
)


def cpu_model() -> str:
    """The CPU's marketing name, or the best description the system offers."""
    if platform.system() == "Darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        try:
            name = subprocess.run(
                command, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            name = ""
        return name or platform.machine() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def machine_info() -> dict:
    return {
        "cpu_model": cpu_model(),
        "architecture": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "system": platform.platform(),
    }


def architecture_note(architecture: str) -> str:
    if architecture.lower() in X86_MACHINES:
        return MACHINE_ONLY_NOTE
    return f"{MACHINE_ONLY_NOTE} {X86_UNMEASURED_NOTE}"


def percentiles(timings_ms: Sequence[float]) -> dict:
    p50, p95 = np.percentile(timings_ms, [50, 95])
    return {"p50_ms": round(float(p50), 2), "p95_ms": round(float(p95), 2), "n": len(timings_ms)}


def _time_queries(encoder: OnnxEncoder, queries: Sequence[str], repeats: int) -> list[float]:
    timings: list[float] = []
    for _ in range(repeats):
        for query in queries:
            start = time.perf_counter()
            encoder.encode_queries([query])
            timings.append((time.perf_counter() - start) * 1000)
    return timings


def measure_latency(
    model_dir: str | Path,
    queries: Sequence[str],
    thread_counts: Sequence[int] = THREAD_COUNTS,
    repeats: int = REPEATS,
) -> dict:
    """Per-query p50 and p95 at each thread count, on one fresh session each."""
    if not queries:
        raise ValueError("latency needs at least one query")

    by_threads: dict[str, dict] = {}
    for threads in thread_counts:
        encoder = OnnxEncoder(model_dir, threads=threads)
        encoder.encode_queries(queries[:WARMUP_QUERIES])
        by_threads[str(threads)] = {
            "threads": threads,
            **percentiles(_time_queries(encoder, queries, repeats)),
        }

    tokens = [encoder.token_count(query) for query in queries]
    manifest = read_manifest(model_dir)
    machine = machine_info()
    return {
        "machine": machine,
        "model": {
            "source": manifest["source_model"],
            "size_mb": manifest["model_mb"],
            "sha256": manifest["files"][MODEL_NAME]["sha256"],
        },
        "timed_span": "encode one query: prompt, tokenize, inference, normalize",
        "n_queries": len(queries),
        "repeats": repeats,
        "mean_tokens_per_query": round(float(np.mean(tokens)), 1),
        "by_threads": by_threads,
        "note": architecture_note(machine["architecture"]),
    }


def format_report(report: dict) -> str:
    machine = report["machine"]
    model = report["model"]
    cpu = f"{machine['cpu_model']} ({machine['architecture']}, {machine['logical_cpus']} logical)"
    workload = f"{report['n_queries']} x {report['repeats']}"
    tokens = report["mean_tokens_per_query"]
    lines = [
        f"CPU: {cpu}",
        f"Model: {model['source']}, {model['size_mb']} MB",
        f"Queries: {workload}, mean {tokens} tokens",
    ]
    for result in report["by_threads"].values():
        lines.append(
            f"{result['threads']} thread(s): p50 {result['p50_ms']} ms, p95 {result['p95_ms']} ms"
        )
    lines.append(f"Note: {report['note']}")
    return "\n".join(lines)


def main(
    model_dir: Annotated[Path, typer.Argument(help="Folder written by export.py.")],
    queries_path: Annotated[Path, typer.Argument(help="A queries.jsonl file.")],
    out: Annotated[Path | None, typer.Option(help="Also write the report here.")] = None,
) -> None:
    queries = [query.text for query in read_jsonl(queries_path, Query)]
    report = measure_latency(model_dir, queries)
    print(format_report(report))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    typer.run(main)
