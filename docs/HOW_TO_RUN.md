# How to run

Every step from a fresh copy, in order. Steps marked **(person)** need people and cannot be automated. Everything else can run unattended: `make rerun` does steps 2 to 4.

## 1. Install

```
uv sync --all-extras
source .venv/bin/activate
make test
```

## 2. Build the corpus

```
hs corpus fetch
hs corpus build
```

Fetching is polite and cached, so a rebuild never hits the sites twice. The build holds out DGCA as an unseen source and splits the rest by groups of linked pages. Check `data/corpus/build_report.json`. KCC requires an explicit source selection and only works if `DATA_GOV_IN_API_KEY` is set.

## 3. Fetch the stand-in query sets

```
hs proxy fetch
```

Hinglish-TOP uses human translations. Patle uses reviewed synthetic paraphrases. They let you check the pipeline before the real test set exists. Their results are always stamped as not a benchmark.

## 4. Score the baselines

```
hs eval baselines --set hinglish_top --split dev
hs eval report --set hinglish_top --split dev
```

API models run only if `OPENAI_API_KEY` or `GEMINI_API_KEY` is set. Cohere is never run: its terms forbid benchmarking.

## V2 public benchmark workflow

Skip steps 5 and 6. Run both [public evaluations](experiments/02-public.md) in this checkout to register Bharat and Hinglish Retrieval Bench queries. Use `hs gen clean --run RUN --public-benchmarks` in step 7, replacing RUN with the generation run name. This checks the expected counts, distinct IDs and test provenance for those two registries. It includes existing local human queries in the overlap filter when present. Verify dataset revisions and passage overlap separately. Use the [v2 evaluation plan](experiments/04-multidomain.md) for final scoring. Commands requiring a local human test set apply only to the optional FAQ workflow.

## 5. Write the test set (person)

Read `docs/TEST_SET_GUIDE.md` first. Then:

```
hs annotate serve
```

Writers type queries from their own needs, without seeing documents. Friends can use a Google Form instead, then `hs annotate import-csv` loads it. Check progress with `hs testset coverage`.

## 6. Freeze, pool and judge (person)

```
hs testset freeze-queries --version v1.0
hs testset pool
hs annotate serve
hs annotate agreement
hs testset freeze-judgments
hs testset gate --set testset
```

Freeze queries before showing results to judges. Freeze judgments before final evaluation. The gate says whether scores on the set may be published.

## 7. Generate training data

Needs Ollama running with the model in `configs/generator.yaml` (`ollama pull qwen3.5:9b`).

```
hs gen estimate
hs gen run
hs gen clean
hs gen check
```

Generation covers training documents only. Cleaning removes anything close to a dev, test or proxy query. Hand-check `data/train/qa_sample.csv` **(person)**.

## 8. Fine-tune

```
hs train prepare
hs train run
hs train regression
```

Start with a short GPU trial and monitor memory. Training uses float32. Model choices are made on dev, never test. `notebooks/kaggle_t4.ipynb` is an optional GPU route.

## 9. Score on the test set, once

```
hs eval run --model eg2-hinglish-v1 --set testset --split test
hs eval report --set testset --split test --model eg2-hinglish-v1
```

Register any new trained model in `configs/models.yaml` with `baseline: false` first. Run this once, at the end.

## 10. Export and serve on CPU

```
hs serve export models/eg2-hinglish-v1 models/eg2-hinglish-v1-int8 --max-seq-length 2048
hs serve verify models/eg2-hinglish-v1-int8 eg2-hinglish-v1 data/testset
hs serve latency models/eg2-hinglish-v1-int8 data/testset/queries.jsonl
hs demo --panel model=models/eg2-hinglish-v1-int8 --panel baseline=models/embeddinggemma-2-int8
```

The panel ids must match `demo/config.json` (`model` and `baseline`). Every corpus page is under
1,300 tokens, so 2048 loses nothing and keeps the CPU export small. For the baseline panel, export
the untuned EmbeddingGemma 2 the same way (save it to `models/embeddinggemma-2` first).

Measure latency on an x86 machine before quoting it. All numbers so far are from an Apple M5 Pro.
