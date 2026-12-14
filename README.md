# Hinglish Search

Search English and Hindi documents with questions written in Roman Hindi or mixed Hindi and English. The project includes a retrieval evaluator, a query annotation app, an EmbeddingGemma 2 fine-tuning pipeline and a side-by-side CPU demo.

## Try it offline after installation

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Run these commands from the repository root.

```sh
uv sync --all-extras
uv run hs eval run --model bm25-char --set tests/fixtures/eval/tiny
```

The example ranks a small set of documents and writes `results/tiny/bm25-char.json`. It requires no API key or model download. Run `make test` for the test suite.

## Evaluate a retrieval model

```sh
uv run hs proxy fetch
uv run hs eval run --model bm25-char --model embeddinggemma-2 --set hinglish_top --split dev
uv run hs eval report --set hinglish_top --split dev
```

This downloads external data and model weights. Check [model settings](configs/models.yaml) for prompts, revisions and supported retrievers.

## Current results

The first experiment fine-tuned Google EmbeddingGemma 2 on 7,504 synthetic questions about Indian public services. The figures below are development MRR@10. Higher scores mean the correct result tends to appear earlier.

| Development task | Base | Fine-tuned v1 |
| --- | ---: | ---: |
| Hinglish-TOP | 0.814 | 0.847 |
| Low word overlap | 0.614 | 0.693 |
| Spelling variations | 0.772 | 0.826 |
| Patle support intents | 0.869 | 0.902 |

The first three rows share source data. These tasks measure matching against English commands or support intents. V2 uses public benchmarks across domains. Local FAQ collection is paused. On two external tasks using INT8, v1 tied the base on Hindi passage top-1 accuracy and improved graded retrieval on a mixed-language corpus, with a drop in designated first answers. See the [public benchmark analysis](docs/experiments/02-public.md).

The [full-precision comparison](docs/experiments/03-attribution.md) also tests 3,000 fictional questions. V1 improved chat shorthand retrieval and confused service names more often.

See the [CPU comparison and error analysis](docs/experiments/01-baselines.md) for quantized results, confidence intervals and reproduction commands.

See the [multi-domain comparison and v2 evaluation plan](docs/experiments/04-multidomain.md) for Granite and keyword baselines, domain results and proposed v2 targets.

[V2 data preparation](docs/experiments/05-pilot.md) covers the reserved public splits and a small synthetic training sample for testing service and policy mix-ups.

The [training source review](docs/experiments/06-sources.md) covers candidate datasets, reuse terms and the first sampling experiment.

## Project guide

- [Run the pipeline](docs/HOW_TO_RUN.md)
- [Architecture and data flow](docs/ARCHITECTURE.md)
- [Training and evaluation decisions](docs/DECISIONS.md)
- [Collect and judge queries](docs/TEST_SET_GUIDE.md)
- [Build the Gradio demo](demo/README.md)

The repository includes source code and small test fixtures. Full datasets, annotations, generated indexes and model weights stay outside Git. The demo requires local model exports and a corpus.

Project code is licensed under [Apache 2.0](LICENSE). External data and model weights retain their respective terms.
