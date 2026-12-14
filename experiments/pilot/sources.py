"""Fetch and profile the two reviewed Bitext CSVs without creating training rows."""

import argparse
import csv
import hashlib
import json
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import httpx

from hinglish_search.paths import EXTERNAL_DIR
from hinglish_search.text import normalize


@dataclass(frozen=True)
class Source:
    repo: str
    filename: str
    digest: str
    rows: int

    @property
    def url(self):
        return f"https://huggingface.co/datasets/bitext/{self.repo}/resolve/main/{self.filename}"


SOURCES = {
    "support": Source(
        "Bitext-customer-support-llm-chatbot-training-dataset",
        "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv",
        "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434",
        26872,
    ),
    "banking": Source(
        "Bitext-retail-banking-llm-chatbot-training-dataset",
        "bitext-retail-banking-llm-chatbot-training-dataset.csv",
        "f306958595d35f3ab50b6f2c8c1fcf1ba63f9c54e4c993c9905f2856082fe67a",
        25545,
    ),
}
MAX_BYTES = 32 * 1024 * 1024


def profile(path, source):
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("CSV exceeds size limit")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != source.digest:
            raise ValueError("Unexpected CSV fingerprint")
    intents = Counter()
    instructions = {}
    conflicts = set()
    blank = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"instruction", "intent", "response", "category"} <= set(reader.fieldnames or []):
            raise ValueError("Unexpected CSV columns")
        for row in reader:
            question = normalize(row["instruction"] or "")
            intent = (row["intent"] or "").strip()
            if not question or not intent or not (row["response"] or "").strip():
                blank += 1
                continue
            intents[intent] += 1
            if instructions.setdefault(question, intent) != intent:
                conflicts.add(question)
    if sum(intents.values()) + blank != source.rows:
        raise ValueError("Unexpected number of records")
    return {
        "url": source.url,
        "sha256": source.digest,
        "license": "CDLA-Sharing-1.0",
        "rows": source.rows,
        "missing_fields": blank,
        "distinct_questions": len(instructions),
        "conflicting_intents": len(conflicts),
        "by_intent": dict(intents),
    }


def inspect(source, root, download=False):
    dest = root / source.filename
    if dest.exists() or not download:
        return profile(dest, source)
    root.mkdir(parents=True, exist_ok=True)
    # Do not replace an existing file or retain unverified downloads.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / "data.csv"
        with httpx.stream("GET", source.url, follow_redirects=True, timeout=30) as response:
            response.raise_for_status()
            with path.open("wb") as out:
                for chunk in response.iter_bytes(chunk_size=65536):
                    if out.tell() + len(chunk) > MAX_BYTES:
                        raise ValueError("CSV exceeds size limit")
                    out.write(chunk)
        report = profile(path, source)
        dest.hardlink_to(path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing CSVs sequentially")
    parser.add_argument("--root", type=Path, default=EXTERNAL_DIR / "candidates" / "bitext")
    args = parser.parse_args()
    failures = []
    for name, source in SOURCES.items():
        try:
            report = inspect(source, args.root, args.download)
            (args.root / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
            print(name, report["rows"], "rows,", report["distinct_questions"], "distinct questions")
        except (OSError, httpx.HTTPError, ValueError, csv.Error) as error:
            failures.append(f"{name}: {error}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
