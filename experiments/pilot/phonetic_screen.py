"""Screen question spelling variants against local benchmark questions."""

import json
from collections import Counter
from pathlib import Path

from hinglish_search.gen.clean import load_protected_texts
from hinglish_search.text import phonetic_tokens

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "data/train/code-clean-v2"


def key(text):
    tokens = phonetic_tokens(text)
    return "".join(tokens) if len(tokens) >= 3 else ""


def main():
    protected = load_protected_texts(public_benchmarks=True)
    keys = {key(text) for values in protected.values() for text in values}
    for base in (ROOT / "data/proxy", ROOT.parent / "data/proxy"):
        for path in base.rglob("queries.jsonl"):
            with path.open(encoding="utf-8") as stream:
                keys.update(key(json.loads(line).get("text", "")) for line in stream)
    keys.discard("")
    if len(keys) < 1000:
        raise ValueError("Incomplete benchmark registry")
    stats = Counter()
    with (FOLDER / "exact-screened.jsonl").open(encoding="utf-8") as src, (
        FOLDER / "phonetic-screened.jsonl"
    ).open("x", encoding="utf-8") as dst:
        for line in src:
            row = json.loads(line)
            if key(row["question"]) in keys:
                stats["phonetic_matches"] += 1
            else:
                dst.write(line)
                stats["remaining"] += 1
    stats["protected_keys"] = len(keys)
    (FOLDER / "phonetic-summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
