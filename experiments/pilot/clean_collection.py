"""Prepare separate, traceable candidates without a language model.

All outputs require further review and benchmark-overlap screening.
"""

import csv
import hashlib
import json
import re
import tarfile
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2] / "data/external/candidates"
OUT = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"
PRIVATE = re.compile(
    r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|https?://|www\.|(?<!\w)@[\w]+|(?<!\d)(?:\+?\d[\s().-]*){10,}(?!\d)"
)
PLACEHOLDER = re.compile(r"\{\{|\}\}|<[^>]{1,100}>")


def clean(value):
    if not isinstance(value, str):
        return ""
    return " ".join(unicodedata.normalize("NFKC", value).split())


def chunks(text, limit=1400):
    """Split long passages into bounded pieces; chunks have no relevance label."""
    words = text.split()
    result, current = [], ""
    for word in words:
        while len(word) > limit:
            if current:
                result.append(current)
                current = ""
            result.append(word[:limit])
            word = word[limit:]
        if len(current) + len(word) + 1 > limit:
            result.append(current)
            current = ""
        current = (current + " " + word).strip()
    if current:
        result.append(current)
    return result


def records():
    for name, filename in [
        ("bitext_banking", "bitext-retail-banking-llm-chatbot-training-dataset.csv"),
        ("bitext_support", "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"),
    ]:
        with (ROOT / "bitext" / filename).open(encoding="utf-8-sig", newline="") as f:
            for n, r in enumerate(csv.DictReader(f), 1):
                yield (
                    name,
                    str(n),
                    "qa",
                    r.get("instruction"),
                    r.get("response"),
                    {"intent": r.get("intent")},
                )
    for batch in pq.ParquetFile(ROOT / "squad/train.parquet").iter_batches(batch_size=256):
        for r in batch.to_pylist():
            answers = (r.get("answers") or {}).get("text") or []
            yield (
                "squad_train",
                str(r["id"]),
                "context_qa",
                r.get("question"),
                r.get("context"),
                {"answer_spans": answers, "title": r.get("title")},
            )
    with (ROOT / "hindi_qa/train.csv").open(encoding="utf-8-sig", newline="") as f:
        for n, r in enumerate(csv.DictReader(f), 1):
            yield (
                "hindi_qa",
                str(n),
                "context_qa",
                r.get("question"),
                r.get("context"),
                {"answer_spans": [r.get("answer", "")]},
            )
    with (ROOT / "hindi_medical/train.jsonl").open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            r = json.loads(line)
            messages = r.get("messages", [])
            users = [m.get("content", "") for m in messages if m.get("role") == "user"]
            assistants = [m.get("content", "") for m in messages if m.get("role") == "assistant"]
            yield (
                "hindi_medical",
                str(n),
                "qa",
                users[0] if len(users) == 1 else "",
                assistants[0] if len(assistants) == 1 else "",
                {"medical_review_required": True},
            )
    with (ROOT / "phinc/PHINC.csv").open(encoding="utf-8-sig", newline="") as f:
        for n, r in enumerate(csv.DictReader(f), 1):
            yield (
                "phinc",
                str(n),
                "translation",
                r.get("Sentence"),
                r.get("English_Translation"),
                {"rights_review_required": True},
            )
    with (ROOT / "massive/aligned-train-candidates.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            yield (
                "massive_train",
                str(r["id"]),
                "translation",
                r.get("hindi"),
                r.get("english"),
                {"scenario": r.get("scenario"), "intent": r.get("intent")},
            )
    with tarfile.open(ROOT / "medquad/source.tar.gz", "r:gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".xml") or member.size > 5_000_000:
                continue
            doc = ET.parse(archive.extractfile(member)).getroot()
            for pair in doc.findall(".//QAPair"):
                yield (
                    "medquad",
                    member.name + "#" + str(pair.get("pid")),
                    "qa",
                    "".join(pair.findtext("Question", default="")),
                    "".join(pair.findtext("Answer", default="")),
                    {
                        "focus": doc.findtext("Focus"),
                        "source_url": doc.get("url"),
                        "medical_review_required": True,
                    },
                )
    with tarfile.open(ROOT / "sgd/source.tar.gz", "r:gz") as archive:
        for member in archive:
            parts = Path(member.name).parts
            if (
                len(parts) != 3
                or parts[1] != "train"
                or not parts[2].startswith("dialogues_")
                or not parts[2].endswith(".json")
                or not member.isfile()
            ):
                continue
            for dialogue in json.load(archive.extractfile(member)):
                turns = dialogue.get("turns", [])
                if turns and turns[0].get("speaker") == "USER":
                    yield (
                        "sgd_train",
                        dialogue["dialogue_id"],
                        "unpaired_request",
                        turns[0].get("utterance"),
                        "",
                        {"services": dialogue.get("services", [])},
                    )
    with (ROOT / "scienceqa_hindi/scienceqa.csv").open(encoding="utf-8-sig", newline="") as f:
        for n, r in enumerate(csv.DictReader(f), 1):
            yield (
                "scienceqa_quarantine",
                str(r.get("question_id") or n),
                "unpaired_request",
                r.get("question_hi"),
                "",
                {
                    "split_unverified": True,
                    "image": bool(clean(r.get("image"))),
                    "choices": r.get("choices"),
                    "answer_index": r.get("answer"),
                },
            )


def process(out=OUT):
    out.mkdir(parents=True, exist_ok=False)
    stats = Counter()
    seen = set()
    with (out / "candidates.jsonl").open("x", encoding="utf-8") as stream:
        for source, identifier, kind, q_raw, doc_raw, meta in records():
            stats[f"{source}:input"] += 1
            q, doc = clean(q_raw), clean(doc_raw)
            if len(q) < 4 or (kind != "unpaired_request" and len(doc) < 4):
                stats[f"{source}:empty_or_short"] += 1
                continue
            # Reject whole items rather than silently altering meaning or exposing private text.
            if (
                PRIVATE.search(q)
                or PRIVATE.search(doc)
                or PLACEHOLDER.search(q)
                or PLACEHOLDER.search(doc)
            ):
                stats[f"{source}:privacy_or_placeholder"] += 1
                continue
            context = (
                json.dumps(meta, sort_keys=True, ensure_ascii=False)
                if kind == "unpaired_request"
                else ""
            )
            digest = hashlib.sha256(
                (kind + "\0" + q.casefold() + "\0" + doc.casefold() + "\0" + context).encode()
            ).hexdigest()
            if digest in seen:
                stats[f"{source}:duplicate"] += 1
                continue
            seen.add(digest)
            data = {
                "source": source,
                "source_id": identifier,
                "kind": kind,
                "question": q,
                "text": doc,
                "metadata": meta,
                "status": "review_required",
            }
            if kind in {"qa", "context_qa"} and len(doc) > 1400:
                data["passages"] = chunks(doc)
                data["passage_match"] = "unverified"
            stream.write(json.dumps(data, ensure_ascii=False) + "\n")
            stats[f"{source}:candidate"] += 1
    (out / "summary.json").write_text(json.dumps(dict(sorted(stats.items())), indent=2) + "\n")
    print(json.dumps(dict(sorted(stats.items())), indent=2))


if __name__ == "__main__":
    process()
