"""Small, monitored Hindi-to-Roman pilot using a pinned third-party model.

Architecture and weights: https://huggingface.co/harishwar017/transliteration_transformer
The matching vocabularies come from the author's transliteration_transformer Space.
Outputs are experimental, not Hinglish-quality or training approved.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import httpx
import psutil
from experiments.pilot.medical_pilot_run import held_source_ids, memory_free_percent
from experiments.pilot.medical_pilot_run import ROOT as HOLD_ROOT

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "data/external/candidates/tiny_romanizer"
HASHES = {
    "weights.pt": "ec42ad768efcf1e517db8f64db9469331a8af95f2b9fff25d7addf01ea917a46",
    "src_stoi.json": "c5d10bb0a20341aab96532bdabba9bb5a72209de1c3426c466c53e55af5bc373",
    "tgt_stoi.json": "4b82b1820fe1a4d0a1316fc64279e5601c450fa38e23b2d9acb5950e1873b037",
}
DEVANAGARI_WORD = re.compile(r"[\u0900-\u0963\u0970-\u097f\u200c\u200d]+")
WORD_OVERRIDES = {"पैर": "pair", "नहीं": "nahin"}
CAPITALIZED = re.compile(r"\b[A-Z][a-z]{2,}\b")
NON_NAMES = {
    "what",
    "which",
    "when",
    "where",
    "who",
    "why",
    "how",
    "based",
    "the",
    "assume",
    "complete",
    "mixing",
    "does",
    "this",
    "these",
    "those",
    "read",
    "after",
    "before",
    "given",
}


def romanize_text(text, transliterate):
    """Replace Devanagari words, retaining unmatched words and flagging failures."""
    flags = []

    def replace(match):
        original = match.group()
        converted = WORD_OVERRIDES.get(original)
        if converted:
            flags.append("applied_known_word_override")
        else:
            converted = transliterate(original)
        if not converted:
            flags.append("unconverted_word")
            return original
        return converted

    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\u0966-\u096f]", lambda m: str(unicodedata.digit(m.group())), text)
    text = DEVANAGARI_WORD.sub(replace, text).replace("।", ".").replace("॥", "..")
    return text, sorted(set(flags))


def name_flags(english, romanized):
    """Flag possible name spelling changes; capitalized non-names can be false positives."""
    names = {
        word.casefold() for word in CAPITALIZED.findall(english) if word.casefold() not in NON_NAMES
    }
    output_words = set(re.findall(r"[a-z]+", romanized.casefold()))
    return ["possible_english_name_spelling_change"] if names - output_words else []


def context_flags(row):
    flags = []
    if row.get("hint_en"):
        flags.append("source_hint_not_in_romanized_query")
    if row.get("choices_en"):
        flags.append("source_choices_not_in_romanized_query")
    if row.get("source") == "scienceqa_natural_science_train" and not {
        "hint_en",
        "choices_en",
    }.issubset(row):
        flags.append("science_context_metadata_missing")
    return flags


def worker(rows):
    import math

    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    class Position(nn.Module):
        def __init__(self):
            super().__init__()
            position = torch.arange(5000, dtype=torch.float).unsqueeze(1)
            scale = torch.exp(torch.arange(0, 128, 2).float() * (-math.log(10000.0) / 128))
            values = torch.zeros(5000, 128)
            values[:, 0::2], values[:, 1::2] = (
                torch.sin(position * scale),
                torch.cos(position * scale),
            )
            self.register_buffer("pe", values.unsqueeze(0))

        def forward(self, value):
            return value + self.pe[:, : value.size(1), :]

    class Encoder(nn.Module):
        def __init__(self, size, pad):
            super().__init__()
            self.embedding = nn.Embedding(size, 128, padding_idx=pad)
            self.pos_encoder = Position()
            layer = nn.TransformerEncoderLayer(128, 4, 256, dropout=0.2, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=2)
            self.dropout, self.pad_idx = nn.Dropout(0.2), pad

        def forward(self, tokens):
            mask = tokens == self.pad_idx
            embedded = self.pos_encoder(self.dropout(self.embedding(tokens)))
            return self.encoder(embedded, src_key_padding_mask=mask), mask

    class Decoder(nn.Module):
        def __init__(self, size, pad):
            super().__init__()
            self.embedding = nn.Embedding(size, 128, padding_idx=pad)
            self.pos_encoder = Position()
            layer = nn.TransformerDecoderLayer(128, 4, 256, dropout=0.2, batch_first=True)
            self.decoder = nn.TransformerDecoder(layer, num_layers=2)
            self.fc_out = nn.Linear(128, size)
            self.dropout, self.pad_idx = nn.Dropout(0.2), pad

        def forward(self, tokens, memory, padding):
            size = tokens.size(1)
            causal = torch.triu(torch.ones(size, size, device=tokens.device), diagonal=1).bool()
            embedded = self.pos_encoder(self.dropout(self.embedding(tokens)))
            output = self.decoder(
                embedded,
                memory,
                tgt_mask=causal,
                tgt_key_padding_mask=tokens == self.pad_idx,
                memory_key_padding_mask=padding,
            )
            return self.fc_out(output)

    class Model(nn.Module):
        def __init__(self, src, tgt):
            super().__init__()
            self.encoder = Encoder(len(src), src["<pad>"])
            self.decoder = Decoder(len(tgt), tgt["<pad>"])

    src = json.loads((ASSETS / "src_stoi.json").read_text(encoding="utf-8"))
    tgt = json.loads((ASSETS / "tgt_stoi.json").read_text(encoding="utf-8"))
    inverse = {value: key for key, value in tgt.items()}
    model = Model(src, tgt)
    state = torch.load(ASSETS / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    cache = {}

    def transliterate(word):
        if word in cache:
            return cache[word]
        if len(word) > 30 or any(char not in src for char in word):
            return None
        encoded = torch.tensor([[src[char] for char in word]], dtype=torch.long)
        memory, padding = model.encoder(encoded)
        tokens = [tgt["<sos>"]]
        for _ in range(30):
            logits = model.decoder(torch.tensor([tokens], dtype=torch.long), memory, padding)
            next_id = int(logits[0, -1].argmax())
            if next_id in (tgt["<eos>"], tgt["<pad>"]):
                break
            tokens.append(next_id)
        else:
            return None
        output = "".join(inverse[index] for index in tokens[1:])
        cache[word] = output or None
        return cache[word]

    results = []
    with torch.inference_mode():
        for row in rows:
            text, flags = romanize_text(row["question_hi"], transliterate)
            flags.extend(context_flags(row))
            english = row.get("question_en")
            if isinstance(english, str) and english.strip():
                flags.extend(name_flags(english, text))
            else:
                flags.append("english_source_not_supplied")
            results.append(
                {
                    "source_id": row["source_id"],
                    "romanized": text,
                    "flags": sorted(set(flags)),
                    "training_approved": False,
                }
            )
    print(json.dumps(results, ensure_ascii=False), flush=True)


def run(rows, output):
    if len(json.dumps(rows, ensure_ascii=False)) > 12000:
        raise ValueError("Pilot input exceeds the total size limit")
    if not 1 <= len(rows) <= 4 or sum(len(row["question_hi"]) for row in rows) > 1000:
        raise ValueError("Pilot accepts at most four questions and 1,000 total characters")
    if sum(len(row.get("question_en", "")) for row in rows) > 2000:
        raise ValueError("English source questions exceed the pilot size limit")
    if len({row["source_id"] for row in rows}) != len(rows):
        raise ValueError("Pilot source IDs must be distinct")
    if output.exists():
        raise FileExistsError(output)
    if held_source_ids(rows):
        raise ValueError("Input includes a locally held source")
    for name, expected in HASHES.items():
        if hashlib.sha256((ASSETS / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected model asset: {name}")
    if memory_free_percent() < 65 or psutil.cpu_percent(interval=1) > 60:
        raise RuntimeError("Machine is too busy to start")
    with httpx.Client(base_url="http://127.0.0.1:11434", timeout=5, trust_env=False) as client:
        active = client.get("/api/ps")
        active.raise_for_status()
        if active.json().get("models"):
            raise RuntimeError("Another local model is loaded")
    env = os.environ.copy()
    env.update(
        {
            name: "1"
            for name in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        }
    )
    process = subprocess.Popen(
        [sys.executable, "-m", "experiments.pilot.tiny_romanizer", "--worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=ROOT,
    )
    process.stdin.write(json.dumps(rows, ensure_ascii=False))
    process.stdin.close()
    readings, started = [], time.monotonic()
    try:
        while process.poll() is None:
            cpu, free = psutil.cpu_percent(interval=2), memory_free_percent()
            readings.append({"cpu_percent": cpu, "memory_free_percent": free})
            if free < 45 or cpu > 85 or time.monotonic() - started > 90:
                raise RuntimeError("Resource limit or timeout reached")
    except Exception:
        process.kill()
        process.wait(timeout=5)
        raise
    stdout, stderr = process.stdout.read(), process.stderr.read()
    if process.returncode:
        raise RuntimeError(f"Romanizer failed: {stderr[-500:]}")
    generated = json.loads(stdout)
    if len(generated) != len(rows) or {x["source_id"] for x in generated} != {
        x["source_id"] for x in rows
    }:
        raise ValueError("Romanizer returned an unexpected set of IDs")
    if not readings:
        readings.append(
            {"cpu_percent": psutil.cpu_percent(), "memory_free_percent": memory_free_percent()}
        )
    with output.open("x", encoding="utf-8") as dst:
        json.dump(
            {
                "model": "harishwar017/transliteration_transformer",
                "model_revision": "e93a82bced3f501af6bc51dca7e0f92fdac0874e",
                "vocabulary_space_revision": "44873509a17d02604254a0a0650024cda54e93e8",
                "local_hold_files_found": sum(
                    (HOLD_ROOT / name).exists()
                    for name in (
                        "general-source-hold.jsonl",
                        "medical-source-hold.jsonl",
                        "scienceqa-translation-hold.jsonl",
                    )
                ),
                "status": "needs_review",
                "results": generated,
                "monitor": readings,
            },
            dst,
            ensure_ascii=False,
            indent=2,
        )
    print(
        f"Saved {len(generated)} unapproved outputs; peak CPU {max(x['cpu_percent'] for x in readings)}%, minimum memory-pressure free {min(x['memory_free_percent'] for x in readings)}%"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(json.load(sys.stdin))
    elif args.input and args.output:
        run(json.loads(args.input.read_text(encoding="utf-8")), args.output)
    else:
        parser.error("--input and --output are required")


if __name__ == "__main__":
    main()
