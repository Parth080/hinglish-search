"""Compare the fictional test with a small cached encoder and keyword search."""

import argparse
import json
from pathlib import Path

import numpy as np
from experiments.controlled.analyze import describe
from experiments.controlled.benchmark import LANGS, STYLES, generate

from hinglish_search.eval.retrievers import _PositiveIdfBM25, word_terms
from hinglish_search.eval.specs import get_spec
from hinglish_search.serve.encoder import sha256_of


def granite(queries, docs):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = get_spec("granite")
    model = SentenceTransformer(
        spec["model"],
        revision=spec["revision"],
        device="cpu",
        local_files_only=True,
        model_kwargs={"dtype": torch.float32},
    )

    def embed(texts, role):
        inputs = [spec[role + "_prompt"] + text for text in texts]
        if any(
            len(ids) > model.max_seq_length
            for ids in model.tokenizer(inputs, truncation=False)["input_ids"]
        ):
            raise ValueError("Input exceeds encoder limit")
        return model.encode(
            inputs, batch_size=8, normalize_embeddings=True, show_progress_bar=False
        )

    return embed(queries, "query") @ embed(docs, "document").T


def summary(scores, facts):
    shape = (len(facts), len(STYLES), len(facts), len(LANGS))
    scores = scores.reshape(shape)
    result = {"overall": describe(scores, facts)["combined"]}
    # Keep the entire candidate pool while slicing questions by family.
    winner = scores.max(axis=3).argmax(axis=2)
    hits = winner == np.arange(len(facts))[:, None]
    families = np.array([f["family"] for f in facts])
    result["by_family"] = {
        family: dict(zip(STYLES, hits[families == family].mean(axis=0).tolist(), strict=True))
        for family in sorted(set(families))
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Folder containing the controlled FP32 runs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = args.directory / "facts.jsonl"
    facts = list(map(json.loads, path.read_text().splitlines()))
    if facts != list(generate()):
        raise ValueError("Unexpected benchmark version")
    report = {"version": sha256_of(path), "models": {}}
    models = report["models"]
    for model in ("embeddinggemma-2", "eg2-hinglish-v1"):
        with np.load(args.directory / f"{model}-fp32.npz") as run:
            if str(run["version"]) != report["version"]:
                raise ValueError("Mismatched facts")
            models[model] = summary(run["scores"], facts)
    queries = [f["brand"] + " " + f["questions"][s] for f in facts for s in STYLES]
    docs = [f["brand"] + " " + f["answers"][s] for f in facts for s in LANGS]
    index = _PositiveIdfBM25(list(map(word_terms, docs)))
    scores = np.stack([index.get_scores(word_terms(q)) for q in queries])
    if (scores.max(axis=1) <= 0).any():
        raise ValueError("No lexical matches")
    models["bm25-word"] = summary(scores, facts)
    del scores, index
    models["granite"] = summary(granite(queries, docs), facts)
    for name, model in models.items():
        print(name, [round(v["top1"] * 100, 1) for v in model["overall"].values()])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
