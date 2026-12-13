# Architecture

One package, `src/hinglish_search`, with one command line, `hs` (`cli.py`). Data flows left to right:

```
sources ──> corpus ──> test set ──> eval ──> report
                │          │          ▲
                └──> gen ──┴─> train ─┴──> serve ──> demo
```

| Module | Job |
|---|---|
| `schema.py` | The data contract: `Doc`, `Query`, `Qrel`, `TrainQuery`, and `doc_to_text`, the one way a document becomes text. |
| `text.py` | Tokenizing across Latin and Devanagari, and a sound-alike key for Hinglish spellings. |
| `metrics.py` | MRR, nDCG, R@1, hit@k, unjudged@k, bootstrap intervals and paired comparisons. Scored per answer group, so a translation counts as the same answer. |
| `hygiene.py` | Dedupe and the leak filter that keeps training queries away from evaluation queries. |
| `testset.py` | Validation, the two-stage freeze, the dev/test split and the publication gate. |
| `corpus/` | Polite cached fetching, one adapter per source in `sources/`, and the build: grouping, linking pages and the held-out split. |
| `annotate/` | The local app where people write and judge queries, plus pooling, agreement and coverage. |
| `proxy/` | Stand-in query sets written by people, and the chat-style reference built from MEDIQ. |
| `eval/` | Retrievers (BM25, dense, hybrid, API, ONNX), the runner with its slices, and the report and chart. |
| `gen/` | Training queries from a local model through Ollama, with attested spelling noise and realism checks. |
| `train/` | Hard-negative mining from open models and training documents only, fine-tuning, the run log and regression checks. |
| `serve/` | ONNX int8 export, the parity check, latency, and the files the demo loads. |

`demo/app.py` is a Gradio app ready for a Hugging Face Space.

Three rules are enforced in code, not left to care:
- Held-out documents never reach training: not through generation, mining or a copy on another page.
- Evaluation queries never reach training: the leak filter runs against dev, test and proxy text.
- A score is stamped NOT A BENCHMARK RESULT unless the gate passes.
