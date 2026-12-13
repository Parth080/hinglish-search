---
title: Hinglish Search
sdk: gradio
sdk_version: 6.31.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Hinglish queries, English and Hindi FAQ documents, on CPU.
---

# Hinglish Search demo

Type a question in Hinglish, English or Hindi. The page shows this model next to the best baseline, side by side. Document embeddings are precomputed. Only your query is encoded, on CPU, with ONNX int8.

## What to expect

- **It covers a few domains only.** The page lists them. There is no telecom or e-commerce content, so those questions will not find an answer.
- **"No good match" is a real answer.** A panel shows it when even the best score is below that panel's threshold. A high score still does not prove that a document answers your question.
- **The threshold may be a placeholder.** The page says so until the threshold has been set on dev queries.
- **Pages go stale.** Each result shows its source name and snapshot date. Results are not legal, tax or financial advice.
- **Results are not links.** Some sources restrict deep linking, so the demo shows source names instead.

## Build it

The folder that holds this file has the source code only. A runnable Space needs models, embeddings and documents, so build one from the project root:

```bash
python -m hinglish_search.serve.export models/<name> models/<name>-int8
python -m hinglish_search.serve.demo_build <folder> \
  --panel model=models/<name>-int8 \
  --panel baseline=<baseline export folder>
python <folder>/app.py
```

Once built, the folder runs offline from local files and needs only `requirements.txt`. ONNX Runtime's telemetry and Gradio's analytics are both turned off. If you push it with git, track `*.onnx`, `*.data` and `*.npy` with Git LFS.

## Settings

`config.json` holds the panel labels, the result count, the domains to list as not covered and the example queries.

- The current values (0.609 fine-tuned, 0.768 base) came from `fix_threshold` on the machine-made `hinglish_top` dev queries (`results/demo-thresholds.json`, 2026-12-09). They beat the old 0.70 guess, which hid every answer from the fine-tuned model, but they are not from human queries, so `calibrated_on` stays `null` and the page keeps its warning.
- `no_match_threshold` is per panel, because each model scores on its own scale. Get the value from `hinglish_search.eval.runner.fix_threshold`, which uses dev queries only, then set `calibrated_on` to say which ones. The page keeps its warning while `calibrated_on` is `null`.
- `examples` is a list of `{"query": ..., "answer_doc_id": ...}`. An example is shown only if its answer document is in the corpus.
