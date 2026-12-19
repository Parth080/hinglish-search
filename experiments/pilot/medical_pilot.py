"""Select five manually inspected medical examples for an LLM pilot; do not run it."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"
IDS = {
    "MedQuAD-master/3_GHR_QA/0001079.xml#2",
    "MedQuAD-master/3_GHR_QA/0000156.xml#2",
    "MedQuAD-master/3_GHR_QA/0000366.xml#2",
    "MedQuAD-master/5_NIDDK_QA/0000201.xml#5",
    "MedQuAD-master/1_CancerGov_QA/0000024_8.xml#5",
}


def main():
    selected = []
    with (ROOT / "medical-review-pool.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["source_id"] in IDS:
                selected.append(row)
    if len(selected) != len(IDS) or {row["source_id"] for row in selected} != IDS:
        raise ValueError("Pilot source IDs are missing or duplicated")
    selected.sort(key=lambda row: row["source_id"])
    output = ROOT / "medical-pilot-input.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(selected, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Prepared {len(selected)} examples for review: {output}")


if __name__ == "__main__":
    main()
