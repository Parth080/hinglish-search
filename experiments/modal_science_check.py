"""Run a bounded comparison with the deployed app, always using the personal profile."""

import json
import os
from pathlib import Path

os.environ["MODAL_PROFILE"] = "parth-abhang"
for key in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_ENVIRONMENT"):
    os.environ.pop(key, None)

import modal  # noqa: E402
from experiments.modal_app import science_context_summary  # noqa: E402

source = (
    Path(__file__).resolve().parents[1] / "data/train/code-clean-v2/scienceqa-text-candidates.jsonl"
)
with source.open(encoding="utf-8") as stream:
    rows = [
        {key: row.get(key) for key in ("question_hi", "hint_en", "choices_en")}
        for row in map(json.loads, stream)
    ]

local = science_context_summary.local(rows)
remote = modal.Function.from_name("hinglish-search", "science_context_summary").remote(rows)
if remote != local:
    raise RuntimeError("Modal and local results differ")
print(json.dumps(remote, indent=2))
