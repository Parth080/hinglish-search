"""Submit the bounded smoke test using only the personal Modal profile."""

import json
import os
from pathlib import Path

os.environ["MODAL_PROFILE"] = "parth-abhang"
for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_ENVIRONMENT"):
    os.environ.pop(name, None)

import modal  # noqa: E402

from experiments.pilot.run_embedding_smoke import validate_payload  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/train/code-clean-v2/hinge-smoke"
RESULT = ROOT / "results/hinge-smoke-v1.json"


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    train = []
    for row in read_rows(DATA / "rows.jsonl"):
        if not row["positive"].startswith("Text\n") or row["negatives"]:
            raise ValueError("Unexpected training row format")
        train.append(
            {
                "source_id": row["doc_id"],
                "query": row["anchor"],
                "positive": row["positive"].removeprefix("Text\n"),
            }
        )
    docs = {r["doc_id"]: r for r in read_rows(DATA / "proxy/hinge/docs.jsonl")}
    dev = [
        {"source_id": r["query_id"], "query": r["text"], "positive": docs[r["query_id"]]["text"]}
        for r in read_rows(DATA / "proxy/hinge/queries.jsonl")
    ]
    validate_payload(train, dev)

    volume = modal.Volume.from_name("hinglish-search-models", create_if_missing=False)
    files = volume.listdir("/embeddinggemma-2", recursive=True)
    if not any(f.path.endswith("/model.safetensors") and f.size == 1084061440 for f in files):
        raise ValueError("The exact base weights must be staged in the project volume first")
    if any(f.path.strip("/").startswith("hinge-smoke-v1") for f in volume.listdir("/")):
        raise FileExistsError("A smoke checkpoint already exists in the project volume")
    result = modal.Function.from_name("hinglish-search", "train_embedding_smoke").remote(train, dev)
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    with RESULT.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
