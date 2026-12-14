# Experiment 05 · Public holdouts and training examples

14 December 2026 · V2 data preparation. Both models stayed frozen. All retrieval figures below describe candidate training examples.

## What is reserved?

The [split manifest](../../experiments/pilot/holdout.json) records normalized content hashes, domain counts and split sizes. The fingerprints exclude the download date. Within each task we found zero shared normalized query strings and zero shared positive answer groups between development and test. We left test scores unopened in this experiment.

| Public source | Development | Reserved test | Test answer groups | Task |
| --- | ---: | ---: | ---: | --- |
| [Hinglish-TOP](https://github.com/google-research-datasets/Hinglish-TOP-Dataset) | 2,005 | 7,713 | 6,907 | Match human translations to English assistant commands |
| [Patle et al.](https://github.com/PrasadDhend/hinglish-semantic-cache-eval) | 104 | 560 | 140 | Match reviewed synthetic paraphrases to support intents |

These are project splits of existing proxy tasks. Both sources have already influenced development. Neither establishes generalization to a fresh industry. Keep the test splits out of model selection. Prior exposure during base pretraining remains unknown.

The [shopping dataset card](https://github.com/tanmay0401/code-mixed-search-benchmark/blob/main/DATASET.md) describes 348 authored queries with labels transferred from Amazon ESCI. Its mappings include approximate matches and many queries are English. Report language slices and a high-confidence mapping subset separately. The [upstream build](https://github.com/tanmay0401/code-mixed-search-benchmark) requires product data. We imported the [query file](https://github.com/tanmay0401/code-mixed-search-benchmark/blob/4ba9ceb646dd1d8302ee77d7fc3efc7ee6bb8bd8/data/benchmark/queries.jsonl) and protected all 348 queries and their English glosses. The file contains 241 English, 66 Roman Hindi, 31 mixed and 10 Hindi queries. All 800 training rows survived both a shopping-only screen and the combined screen. The clone lacks the product corpus and relevance judgments. Passage overlap and retrieval scores remain pending.

## Why these examples?

V1 sometimes finds the right policy at a different service. A training example can explicitly contrast those two answers. For each question we select one wrong answer from either of two categories.

- **Service error.** The correct policy at a similarly named service with a different answer.
- **Policy error.** Another policy at the correct service.

The [source templates](../../experiments/pilot/intents.psv) cover ten domains with four intents each. Each intent has four fictional services and five wordings. That yields 800 candidate rows against 160 short English documents. The five styles are clean Hinglish, chat, Roman Hindi, English and Hindi. Service names remain in Latin script. The invented policies have no real-world authority.

All 800 rows passed screening against 24,880 distinct evaluation question strings and 13,438 distinct passages in the local run. We checked full and name-stripped anchors with the existing exact, phonetic, token and character filters. We compared document bodies and formatted passages by normalized equality. Character similarity uses blocks of 1,000 protected texts to bound memory, so its weights can differ from a global fit. Semantic overlap can remain.

## Did the models struggle?

We used the same 160-document search pool for both INT8 models. A correct first answer needs both the right service and policy.

| Model | Correct first | Wrong service | Wrong policy at right service |
| --- | ---: | ---: | ---: |
| Base | 604 | 139 | 57 |
| V1 | 556 | 214 | 30 |

We then used the base to rank three eligible alternatives of the assigned kind per question and kept the highest-scoring one. This changed 428 negatives. The selected wrong answer outranked the positive in 108 cases, up from 59. This measures how challenging the pairs are for the miner. Whether learning from them improves retrieval remains untested.

## Reproduce locally

Use the existing proxy sets, [public registries](02-public.md), [controlled probes](03-attribution.md) and verified local INT8 exports. Install the serve dependencies. Run from the repository root. Use `--proxy PATH` with reserve and seed when the proxy tasks live in another checkout.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
uv run --offline python -m experiments.pilot.reserve
uv run --offline python -m experiments.pilot.seed
uv run --offline python -m experiments.pilot.difficulty models/embeddinggemma-2-int8 --mine
uv run --offline python -m experiments.pilot.difficulty models/eg2-hinglish-v1-int8
```

With the upstream shopping query file available, run `uv run --offline python -m experiments.pilot.shopping PATH/TO/queries.jsonl` before seed generation. The importer protects both original queries and glosses. It does not fetch or score products.

The ignored folder `data/train/v2-seed/` holds documents, original rows, mined rows and audit records. The two row files are alternatives. Combining them would double-count anchors. Regenerate the mined file after any seed change and verify the input hashes. Keep the seed separate until comparing training with and without it. Expanding the same templates to 25,000 rows would add little linguistic diversity. Prioritize independent licensed sources, more natural questions, Hindi documents and non-numeric answers.
