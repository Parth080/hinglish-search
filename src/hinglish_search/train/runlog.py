"""An append-only record of every run.

Each run adds one JSON line with its settings, hashes of the data it saw and its
metrics, so any number can be traced to what produced it. Failed runs are logged
too. A log of only the runs that worked would hide how many were tried.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from hinglish_search.paths import RUNS

LOG_NAME = "log.jsonl"
VERSIONED_PACKAGES = ("torch", "transformers", "sentence-transformers")


def sha256_file(path: str | Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _finite(value: Any) -> Any:
    """Replace NaN and infinity with None, which strict JSON readers can parse."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(item) for item in value]
    return value


def run_record(
    run_name: str,
    config: Mapping[str, Any],
    rows_path: str | Path,
    docs_path: str | Path,
    metrics: Mapping[str, Any] | None,
    error: str | None = None,
) -> dict[str, Any]:
    """Describe one run. ``error`` is set only when the run failed."""
    return {
        "run_name": run_name,
        "finished_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "failed" if error else "ok",
        "error": error,
        "config": dict(config),
        "train_rows_sha256": sha256_file(rows_path),
        "corpus_sha256": sha256_file(docs_path),
        "metrics": dict(metrics or {}),
        "versions": {package: version(package) for package in VERSIONED_PACKAGES}
        | {"python": platform.python_version()},
    }


def append_run(record: Mapping[str, Any], runs_dir: str | Path = RUNS) -> Path:
    """Append one line to the run log and return its path."""
    log_path = Path(runs_dir) / LOG_NAME
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_finite(record), ensure_ascii=False, sort_keys=True, allow_nan=False)
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    return log_path
