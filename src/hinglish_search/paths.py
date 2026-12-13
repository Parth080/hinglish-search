"""Where everything lives. Import these instead of hard-coding paths."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"

CORPUS_DIR = DATA / "corpus"
CORPUS_RAW_DIR = CORPUS_DIR / "raw"  # one <source_id>.jsonl per source
DOCS_PATH = CORPUS_DIR / "docs.jsonl"  # the built corpus, with group_id and split
SOURCES_PATH = CORPUS_DIR / "sources.jsonl"  # licence record for every source

# Each query set is a directory holding queries.jsonl and qrels.jsonl.
TESTSET_DIR = DATA / "testset"  # hand-written by a person; the official benchmark
PILOT_DIR = DATA / "pilot"  # LLM-written smoke test; never publishable
PROXY_DIR = DATA / "proxy"  # human parallel corpus; an independent proxy task

TRAIN_DIR = DATA / "train"
EXTERNAL_DIR = DATA / "external"  # downloaded third-party data, not republished
CACHE_DIR = DATA / "cache"
