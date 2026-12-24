# Experiment 01 · Does v1 improve retrieval?

14 December 2026 · Development data only · No training in this experiment

**V1 was most useful when the query shared few words with the answer.** On that subset it placed 52 more correct answers first than the original model did. Customer support remains an open question. V1 solved some refund requests better and confused some account and payment problems.

## What we compared

The question was whether fine-tuning helped the model people would actually run. We compared the CPU INT8 exports of EmbeddingGemma 2 and v1 with the same prompts, 2,048-token limit and four threads. Neither export truncated a document. Older README numbers describe the training run before quantization, so small differences are expected.

Word BM25 rewards matching terms. It tells us how far we can get without embeddings. [IBM Granite 107M](https://huggingface.co/ibm-granite/granite-embedding-107m-multilingual) was an available multilingual comparison. IBM omits Hindi from its supported language list. This limits what a win over Granite tells us.

[Hinglish-TOP](https://github.com/google-research-datasets/Hinglish-TOP-Dataset) asks a model to recover the corresponding English command from 9,546 documents. The low-overlap subset retains queries that share at most a quarter of their tokens with the answer. The spelling test changes words using attested variants. Both reuse IDs from the main set. [Patle](https://github.com/PrasadDhend/hinglish-semantic-cache-eval) matches support questions to 166 English intent descriptions. Its 104 development queries are four paraphrases of each of 26 intents.

These datasets influenced model development. The two independent sources cover assistant commands and support intents. They cannot establish generalization to other industries or Hindi documents.

## Reading the results

MRR@10 gives one point for the first correct result at rank 1, half a point at rank 2, a third at rank 3 and zero beyond rank 10. Average those points across queries. Higher is better. The evaluator credits equivalent answer groups once.

| Development set | Queries | BM25 | Granite | Base INT8 | V1 INT8 | V1 − base, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Hinglish-TOP | 2,005 | .7345 | .7490 | .8145 | .8468 | +.0324 [.0200, .0440] |
| Low overlap | 587 | .3872 | .4478 | .6149 | .6954 | +.0805 [.0532, .1077] |
| Respelled | 1,292 | .7069 | .7244 | .7698 | .8237 | +.0540 [.0403, .0680] |
| Support | 104 | .5015 | .6333 | .8745 | .8895 | +.0150 [−.0291, .0599] |

Top-1 counts only the first result. nDCG@10 rewards putting higher relevance grades earlier. These metrics answer different questions. For example, v1 improved music MRR but placed two fewer correct music answers first.

| Set | Top-1 base → v1 | nDCG@10 base → v1 | Fixed | Lost | Both missed first place |
| --- | --- | --- | ---: | ---: | ---: |
| Hinglish-TOP | 75.61% → 79.20% | .8411 → .8705 | 154 | 82 | 335 |
| Low overlap | 51.62% → 60.48% | .6653 → .7382 | 81 | 29 | 203 |
| Respelled | 70.82% → 76.93% | .7982 → .8480 | 116 | 37 | 261 |
| Support | 78.85% → 82.69% | .9040 → .9146 | 9 | 5 | 13 |

To estimate uncertainty, we paired each query's two scores and grouped together queries connected by a shared correct answer. We resampled whole groups 10,000 times with seed 13, calculating each mean over the sampled queries. The groups numbered 1,751, 521, 1,207 and 26 respectively. The support interval includes zero. Four extra correct answers could reflect which intents happened to be sampled. The intervals describe sampling variation within these tasks and do not account for model selection.

## Three lessons for the next experiment

### Compare the same questions when testing spelling

We verified identical IDs and judgments for all 1,292 original and changed queries. On those exact questions, base MRR fell from .7983 to .7698 after respelling. V1 fell from .8434 to .8237. The difference in the two penalties was .0089 with a 95% interval from −.0035 to .0216. V1 scored higher overall, but we cannot yet attribute its advantage specifically to spelling robustness.

### Check the errors behind an average

| Support intent family | Queries | Base correct first | V1 correct first |
| --- | ---: | ---: | ---: |
| Returns | 20 | 11 | 16 |
| Account | 20 | 16 | 17 |
| Billing | 16 | 14 | 15 |
| Orders | 28 | 24 | 23 |
| Subscription | 12 | 11 | 10 |
| Technical | 8 | 6 | 5 |

Returns alone gained five. The other families together lost one. V1 distinguished refund timing from refund status in two cases. In a regression, it matched a failed UPI transaction to general UPI problems. Such closely related wrong answers are useful hard negatives. Source new examples independently and keep evaluation examples out of training.

### Freeze how documents become text

The quick check encoded document bodies in file order. The project sorts by document ID before batching and adds a title, which is a period on these sets. Repeating both choices separately gave the following correct counts out of 104.

| Document order | Body only, base / v1 | Title and body, base / v1 |
| --- | --- | --- |
| File order | 81 / 84 | 83 / 86 |
| ID order | 82 / 84 | 82 / 86 |

Order affects how equal-length texts share batches in this encoder. The experiment established a change in the rankings. It did not isolate the precise numerical cause. Use ID order and the project formatter for internal comparisons. Follow each external benchmark's raw-passage protocol separately.

## What v1 actually learned from

The corpus and training hashes matched the saved training run. All 7,504 unique training queries and their negatives referenced training documents, and each negative belonged to a different answer group from its positive. The project's similarity checks flagged zero training queries against these development queries. They can miss semantic paraphrases.

| Positive document domain | English | Hindi | Total |
| --- | ---: | ---: | ---: |
| Tax | 2,731 | 2,620 | 5,351 |
| Government schemes | 1,004 | 933 | 1,937 |
| Banking | 130 | 0 | 130 |
| Public grievances | 86 | 0 | 86 |

Tax and schemes supplied 97.1% of training pairs. All Hindi positives came from those two domains. **Prioritize diverse Hindi passages and confusing support intents in the next data pilot.** Adding more tax questions alone would leave both gaps.

## Reproduce the comparison

From an installed checkout with proxy data under `data/proxy` and both exports under `models`, run the following in a shell. For a new checkout use `uv sync --all-extras` first. The exports are separate local artifacts.

```sh
uv run python -m hinglish_search.eval.compare \
  models/embeddinggemma-2-int8 models/eg2-hinglish-v1-int8 --controls
```

Use `--proxy-dir PATH` to read existing proxy files outside the checkout. The comparison command saves both individual results and grouped differences in `results/comparison`. The standard JSON contains per-query metrics and individual query-based intervals. The paired intervals above use the additional grouped analysis described earlier. Export manifest SHA-256 prefixes were `4456dfe2c8a846fb` for base and `fc1eaa90ec01c180` for v1. Python 3.12.13, ONNX Runtime 1.31.1 and Sentence Transformers 6.2.0 were used.

## Next independent checks

[Hinglish Retrieval Bench](https://huggingface.co/datasets/rahul27474/hinglish-retrieval-bench) uses synthetic graded passages. Use nDCG@10 as the primary metric. An answer on the same topic earns partial credit and also counts as a hit for MRR. [Bharat](https://huggingface.co/datasets/eulogik/bharat-retrieval-benchmark) tests Roman queries against Hindi passages. Its 100 pairs are useful for catching large regressions. Both datasets were subsequently evaluated in [Experiment 02](02-public.md).

```sh
for task in bharat hinglish hindi english
do
  uv run python -m hinglish_search.eval.public "$task" \
    models/embeddinggemma-2-int8 models/eg2-hinglish-v1-int8
done
```

The command supports `--local PATH` for a downloaded dataset root or `--revision COMMIT` for a pinned Hub revision. Results are keyed by input and model hashes under `results/public`. External queries are marked test-only and written under `data/proxy/external` for the leak filter. Run cleaning from the same checkout. Keep external relevance judgments outside checkpoint selection.

The [product search benchmark](https://github.com/tanmay0401/code-mixed-search-benchmark/blob/main/DATASET.md) needs a separate ESCI data preparation step. Its grades span 0–3, while our FAQ schema accepts 0–2. Preserve the original gains and report Roman Hindi and code-mixed queries separately when adding that adapter.

For a training pilot, investigate [Hinglish Retrieval Train](https://huggingface.co/datasets/rahul27474/hinglish-retrieval-train) and [Bitext support intents](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/blob/main/README.md). Check source terms, duplicates and independent test coverage first. Keep the same-generator training data in a separate experiment because performance on the related synthetic benchmark may reflect shared writing style.
