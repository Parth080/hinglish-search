"""Run a checkpointed 70-question pilot in 10 monitored batches of seven."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from experiments.pilot.general_quality import check as check_general

ROOT = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["medical", "general"], default="medical")
    args = parser.parse_args()
    rows = json.loads((ROOT / f"{args.dataset}-eval-70.json").read_text(encoding="utf-8"))
    if len(rows) != 70:
        raise ValueError("Expected 70 pilot items")
    for batch in range(10):
        in_path = ROOT / f"{args.dataset}-eval70-input-{batch + 1:02d}.json"
        out_path = ROOT / f"{args.dataset}-eval70-result-{batch + 1:02d}.json"
        if out_path.exists():
            result = json.loads(out_path.read_text(encoding="utf-8"))
            expected_rows = rows[batch::10]
            if result["input"] != expected_rows:
                raise ValueError("Existing batch is inconsistent or requires review")
            if args.dataset == "general":
                source_by_id = {row["source_id"]: row for row in expected_rows}
                previous_flags = sum(
                    bool(
                        check_general(
                            source_by_id[q["id"]]["question"],
                            q.get("hinglish", ""),
                            answers=source_by_id[q["id"]].get("answer_spans", []),
                        )
                    )
                    for q in result["questions"]
                )
            else:
                previous_flags = sum(bool(q["quality_flags"]) for q in result["questions"])
            if previous_flags > 2:
                raise ValueError("Existing batch is inconsistent or requires review")
            print("Already completed batch", batch + 1, flush=True)
            continue
        expected = rows[batch::10]
        if in_path.exists():
            if json.loads(in_path.read_text(encoding="utf-8")) != expected:
                raise ValueError("Existing batch input changed")
        else:
            in_path.write_text(json.dumps(expected, ensure_ascii=False, indent=2) + "\n")
        print("Starting batch", batch + 1, "of 10", flush=True)
        command = [
            sys.executable,
            "-m",
            "experiments.pilot.medical_pilot_run",
            "--model",
            "qwen3.5:9b",
            "--input",
            str(in_path),
            "--output",
            str(out_path),
        ]
        if args.dataset == "general":
            command.extend(["--mode", "general", "--literal"])
        subprocess.run(command, check=True)
        result = json.loads(out_path.read_text(encoding="utf-8"))
        flagged = sum(bool(q["quality_flags"]) for q in result["questions"])
        print("Flagged for review:", flagged, "of", len(expected), flush=True)
        if flagged > 2:
            raise RuntimeError("Paused after too many quality flags")
        if batch < 9:
            time.sleep(10)
    print("Pilot complete; every item still requires review.")


if __name__ == "__main__":
    main()
