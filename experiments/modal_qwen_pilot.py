"""Prepare and run one small Qwen pilot using the personal Modal profile."""

import json
import os
import sys
from pathlib import Path

os.environ["MODAL_PROFILE"] = "parth-abhang"
for key in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_ENVIRONMENT"):
    os.environ.pop(key, None)

import modal  # noqa: E402

from experiments.pilot.source_holds import held_source_ids  # noqa: E402

FOLDER = Path(__file__).resolve().parents[1] / "data/train/code-clean-v2"


def main():
    if sys.argv[1:] == ["prepare"]:
        print(json.dumps(modal.Function.from_name("hinglish-search", "prepare_qwen").remote()))
    elif sys.argv[1:] == ["run"]:
        source = FOLDER / "preserve-terms-pilot-input.json"
        output = FOLDER / "modal-qwen-pilot-output.json"
        if output.exists():
            raise FileExistsError(output)
        for name in (
            "general-source-hold.jsonl",
            "medical-source-hold.jsonl",
            "scienceqa-translation-hold.jsonl",
        ):
            if not (FOLDER / name).exists():
                raise FileNotFoundError(FOLDER / name)
        rows = json.loads(source.read_text(encoding="utf-8"))
        if not 1 <= len(rows) <= 4 or held_source_ids(rows):
            raise ValueError("Invalid inputs or source on hold")
        result = modal.Function.from_name("hinglish-search", "qwen_small_pilot").remote(
            [row["question"] for row in rows]
        )
        result["source_ids"] = [row["source_id"] for row in rows]
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
        print(f"Saved {len(result['questions'])} unapproved questions to {output}")
    else:
        raise SystemExit("Usage: python -m experiments.modal_qwen_pilot prepare|run")


if __name__ == "__main__":
    main()
