"""Matched fictional policy retrieval. Run from the repository root."""

import argparse
import csv
import json
import random
import re
from pathlib import Path

import numpy as np

from hinglish_search.paths import PROXY_DIR, RESULTS
from hinglish_search.schema import Query, write_jsonl
from hinglish_search.serve.encoder import OnnxEncoder, check_files, read_manifest, sha256_of

POLICIES = Path(__file__).with_name("policies.psv")
STYLES = ("en", "hi", "roman", "mixed", "chat", "typo")
LANGS = ("en_doc", "hi_doc", "mixed_doc")
PRICE = {"reschedule", "deposit", "late", "cleaning"}


def typo(text, rng):
    """Transpose two different internal letters in a word, preserving the brand."""
    choices = [
        i
        for word in re.finditer("[a-zA-Z]{4,}", text)
        for i in range(word.start() + 1, word.end() - 2)
        if text[i] != text[i + 1]
    ]
    i = rng.choice(choices)
    return text[:i] + text[i + 1] + text[i] + text[i + 2 :]


def generate():
    rng = random.Random(310)
    with POLICIES.open(encoding="utf-8") as f:
        policies = list(csv.DictReader(f, delimiter="|"))
    families = list(dict.fromkeys(row["family"] for row in policies))
    names = [
        a + b
        for a in ("Vey", "Zun", "Kri", "Tor", "Luv", "Miv", "Pru", "Xal", "Nyr", "Bex")
        for b in ("naro", "vilo", "suni", "vara", "deno", "lumi", "kavi", "telo", "pira", "zori")
    ]
    rng.shuffle(names)
    for j, name in enumerate(names):
        for row in policies:
            if row["family"] != families[j % len(families)]:
                continue
            key = row["intent"]
            value = rng.randint(2, 8)
            if key in PRICE:
                value = rng.randint(5, 99) * 10
            elif key == "attendance":
                value = rng.randint(10, 19) * 5
            elif key in {"boarding", "address", "bags"}:
                value = rng.randint(2, 9) * 5
            questions = {s: row[s] for s in STYLES[:-1]}
            questions["typo"] = typo(row["mixed"], rng)
            yield {
                "id": name + "-" + key,
                "brand": name,
                "family": row["family"],
                "intent": key,
                "value": value,
                "questions": questions,
                "answers": {s: row[s].replace("#", str(value)) for s in LANGS},
            }


def build(out):
    facts = list(generate())
    brands = {f["brand"] for f in facts}
    queries = [
        Query(
            query_id=f["id"] + "-" + s,
            text=f["brand"] + " " + f["questions"][s],
            provenance="llm-pilot",
            split="test",
            domain=f["family"],
        )
        for f in facts
        for s in STYLES
    ]
    if (
        len(brands) != 100
        or len(facts) != 500
        or len({f["id"] for f in facts}) != 500
        or len({q.text for q in queries}) != 3000
    ):
        raise ValueError("Expected 100 brands, 500 distinct facts and 3,000 unique questions")
    path = out / "facts.jsonl"
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in facts), encoding="utf-8"
    )
    write_jsonl(out / "queries.jsonl", queries)
    write_jsonl(
        PROXY_DIR / "synthetic" / "controlled" / sha256_of(path)[:16] / "queries.jsonl", queries
    )
    return facts


def encode(path, mode, queries, docs):
    if mode == "int8":
        check_files(path)
        enc = OnnxEncoder(path)
        if enc.count_truncated_documents(docs):
            raise ValueError("Truncated document")
        return enc.encode_queries(queries), enc.encode_documents(docs)
    import torch
    from sentence_transformers import SentenceTransformer

    from hinglish_search.seqlen import set_max_length

    torch.set_num_threads(4)
    enc = SentenceTransformer(
        str(path), device="cpu", local_files_only=True, model_kwargs={"dtype": torch.float32}
    )
    enc.eval()
    if any(p.is_floating_point() and p.dtype != torch.float32 for p in enc.parameters()):
        raise ValueError("FP32 weights required")
    set_max_length(enc, 2048)
    manifest = read_manifest(str(path) + "-int8")

    def embed(texts, key):
        prompt = manifest[key + "_prompt"]
        if prompt != enc.prompts[key] or any(
            len(t) > 2048
            for t in enc.tokenizer([prompt + x for x in texts], truncation=False)["input_ids"]
        ):
            raise ValueError("Check prompt and token cap")
        return enc.encode(
            texts,
            batch_size=8,
            prompt=prompt,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    return embed(queries, "query"), embed(docs, "document")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=RESULTS / "controlled")
    parser.add_argument("--mode", choices=["build", "fp32", "int8"], default="build")
    args = parser.parse_args()
    out = args.output
    facts = build(out)
    version = sha256_of(out / "facts.jsonl")
    print("Dataset", version, flush=True)
    if args.mode == "build":
        return
    queries = [f["brand"] + " " + f["questions"][s] for f in facts for s in STYLES]
    docs = [f["brand"] + " " + f["answers"][s] for f in facts for s in LANGS]
    for model in ["embeddinggemma-2", "eg2-hinglish-v1"]:
        path = args.models / (model + ("-int8" if args.mode == "int8" else ""))
        digest = sha256_of(path / ("manifest.json" if args.mode == "int8" else "model.safetensors"))
        print("Encoding", path, digest, flush=True)
        q, d = encode(path, args.mode, queries, docs)
        for array in (q, d):
            if not np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-5):
                raise ValueError("Invalid embeddings")
        scores = (q @ d.T).reshape(len(facts), len(STYLES), len(facts), len(LANGS))
        dest = out / f"{model}-{args.mode}.npz"
        np.savez(dest, scores=scores, weights=digest, version=version)
        print("Saved", dest, scores.shape, flush=True)


if __name__ == "__main__":
    main()
