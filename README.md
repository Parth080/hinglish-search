# Hinglish Search

A research project exploring semantic search for questions written in Hinglish, Romanized Hindi, Hindi and English. It fine-tunes an English–Hindi embedding model and compares it with the original model on retrieval tasks.

**Status:** Research prototype, complete. This project is not maintained as a production service.

## What it does

A search model converts a query and candidate documents into vectors, then ranks documents by similarity. For example, a query such as `passport renewal kaise kare` can be matched with a relevant English or Hindi passage even when the words do not match exactly. Retrieval identifies candidate passages; it does not guarantee that an answer is correct.

The released model builds on EmbeddingGemma 2 and was trained on 7,504 synthetic questions about Indian public services. The repository includes data preparation, evaluation, training and a local CPU demo.

## Results

Higher is better. Development scores were used during the project; they are not an independent final test.

| Development task | Metric | Base | Fine-tuned |
| --- | --- | ---: | ---: |
| Hinglish-TOP | MRR@10 | 0.814 | **0.847** |
| Low word overlap | MRR@10 | 0.614 | **0.693** |
| Spelling variations | MRR@10 | 0.772 | **0.826** |
| Patle support intents | MRR@10 | 0.869 | **0.902** |

The first three development tasks share source data. MRR measures how highly a relevant result is ranked; it is not the percentage of correct answers.

We also evaluated frozen models on public retrieval datasets. The table shows the CPU INT8 comparison; full-precision results and confidence intervals are in the linked reports.

| Public task | Metric | Base | Fine-tuned |
| --- | --- | ---: | ---: |
| Bharat cross-script retrieval (100 queries) | Correct first | 94/100 | 94/100 |
| Hinglish Retrieval Bench (5,439 synthetic queries) | nDCG@10 | 0.7173 | **0.7311** |
| Hinglish Retrieval Bench | Designated passage first | **17.98%** | 16.47% |

Graded ranking improved on Hinglish Retrieval Bench, while its designated passage appeared first less often. Some questions in that dataset repeat with different designated passages, so strict first-place accuracy has limits. The small Bharat test does not establish a reliable improvement. See [public evaluation](docs/experiments/02-public.md) and [full-precision and controlled comparisons](docs/experiments/03-attribution.md).

## Lessons and limitations

- **Synthetic training data is narrow.** Most training questions concern Indian public services. Results do not establish performance across all topics, dialects or real user searches.
- **Better ranking can come with trade-offs.** The model improved overall graded ranking on one public task but lost designated first-place answers. In a fictional service test, it confused service names more often even as chat-style retrieval improved.
- **Mixed scripts are difficult.** Exact keyword matching struggles across Roman and Devanagari scripts. Fine-tuning helped some mixed-language cases, but also changed the model's script preferences.
- **Data quality matters.** Synthetic questions, incomplete passages and translated text can contain meaning changes or unsupported claims. Automated matching cannot prove a question is answerable.
- **Scores are not answers.** Retrieval scores do not establish factual accuracy, and the prototype is not validated for medical, legal or financial decisions.
- **Benchmark independence has limits.** We checked normalized and near-copy overlap with the released training set, but paraphrases and pretraining exposure cannot be ruled out.

## Get started

Install Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync
uv run hs eval run --model bm25-char --set tests/fixtures/eval/tiny
```

This small offline fixture exercises the evaluator without a model download. To fetch the development datasets and compare baselines:

```bash
uv sync --extra ml --extra vision-deps
uv run hs proxy fetch
uv run hs eval run --model bm25-char --model embeddinggemma-2 --set hinglish_top --split dev
uv run hs eval report --set hinglish_top --split dev
```

The second workflow downloads external datasets and model weights. See [how to run](docs/HOW_TO_RUN.md), [model configuration](configs/models.yaml), and the [demo guide](demo/README.md) for prerequisites and commands. Public benchmark reproduction commands and pinned dataset revisions are in the [evaluation report](docs/experiments/02-public.md).

## Model and project files

- **Model weights and supporting artifacts:** [Hugging Face model repository](https://huggingface.co/Parth0124/hinglish-model) (private until its owner publishes it).
- **Implementation:** [`src/hinglish_search`](src/hinglish_search); tests are in [`tests`](tests).
- **Method:** [architecture](docs/ARCHITECTURE.md) and [training decisions](docs/DECISIONS.md).
- **Evaluation:** [baseline analysis](docs/experiments/01-baselines.md), [public datasets](docs/experiments/02-public.md), and [controlled tests](docs/experiments/03-attribution.md).

## License

Project code is licensed under [Apache 2.0](LICENSE). The base model, external datasets and other third-party assets have their own terms; review those terms separately before use or redistribution.
