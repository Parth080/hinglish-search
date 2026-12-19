"""Generate five Hinglish questions from fictional seed examples for review."""

import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
SEED = ROOT / "data/train/v2-seed/mined.jsonl"
OUT = ROOT / "data/train/qwen-small-test.json"


def main():
    rows, seen = [], set()
    with SEED.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            intent = row["doc_id"].rsplit("-", 1)[-1]
            if row["anchor"].isascii() and row["anchor"].endswith("?") and intent not in seen:
                seen.add(intent)
                rows.append({"id": row["doc_id"], "question": row["anchor"], "passage": row["positive"]})
            if len(rows) == 5:
                break
    if len(rows) != 5:
        raise ValueError("Insufficient fictional examples")
    if OUT.exists():
        raise FileExistsError(OUT)
    prompt = (
        "Rewrite each question in casual Roman-script Hinglish as a search query. "
        "Preserve the exact service name and meaning. Do not add facts. "
        "Return JSON only: an object with a questions array containing 5 objects, "
        "each with id and hinglish fields. Examples to rewrite:\n" + json.dumps(rows)
    )
    with httpx.Client(base_url="http://127.0.0.1:11434", timeout=180, trust_env=False) as client:
        tags = client.get("/api/tags")
        tags.raise_for_status()
        models = [m for m in tags.json()["models"] if m["name"] == "qwen3:8b"]
        if len(models) != 1 or models[0].get("remote_host") or models[0].get("remote_model"):
            raise ValueError("Local Qwen 3 8B model unavailable")
        response = client.post("/api/chat", json={"model": "qwen3:8b", "stream": False,
            "think": False, "keep_alive": 0, "format": "json", "options": {
                "num_ctx": 2048, "num_predict": 512, "num_thread": 4, "temperature": 0.3},
            "messages": [{"role": "user", "content": prompt}]})
        response.raise_for_status()
        result = response.json()
    generated = json.loads(result["message"]["content"])
    OUT.write_text(json.dumps({"source": "fictional-v2-seed", "input": rows,
        "model": "qwen3:8b", "digest": models[0]["digest"], "output": generated,
        "status": "experimental-not-approved-for-training"}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Saved small test to", OUT)


if __name__ == "__main__":
    main()
