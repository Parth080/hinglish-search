# Experiment 04 · Expanding the benchmark

14 December 2026 · We compared a second embedding model and keyword search on the [fictional benchmark](03-attribution.md). V2 uses public benchmarks. The local human collection is paused.

## Results on fictional services

Each cell is the percentage of 500 questions whose first result gave the correct service and policy in any language. The three neural models ran on CPU in FP32. Word BM25 is a keyword baseline. Names appear exactly in queries and documents, so literal matching has an advantage.

| Model | English | Hindi | Roman Hindi | Clean Hinglish | Chat | One typo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Word BM25 | 92.0 | 100.0 | 44.0 | 84.0 | 68.0 | 82.0 |
| IBM Granite multilingual 107M | 97.0 | 94.2 | 38.0 | 82.0 | 55.6 | 78.6 |
| EmbeddingGemma 2 | 96.6 | 99.6 | 85.6 | 95.0 | 80.4 | 95.4 |
| Hinglish v1 | 99.4 | 99.6 | 82.0 | 92.8 | 93.4 | 94.2 |

### Where did chat improve?

We kept all 1,500 documents in search and grouped the questions by domain. Each column has 100 questions drawn from five intent templates. A difference of one point means one query changed the net result.

| Model | Education | Streaming | Rentals | Shopping | Travel |
| --- | ---: | ---: | ---: | ---: | ---: |
| Word BM25 | 100 | 80 | 60 | 40 | 60 |
| Granite | 78 | 79 | 36 | 17 | 68 |
| EmbeddingGemma 2 | 94 | 95 | 80 | 72 | 61 |
| Hinglish v1 | 91 | 96 | 100 | 97 | 83 |

V1 gained 25 correct shopping results and 22 travel results, but lost three in education. Word BM25 kept the right service in all 500 chat cases while choosing the wrong policy 160 times. V1 chose the wrong service 29 times and the wrong policy within the right service four times. Test whether matching names alongside semantic search helps before adding complexity to training. These template results cannot estimate accuracy on real customer traffic.

### Reproduce the comparison

Use the FP32 files from Experiment 03 and the [configured Granite revision](../../configs/models.yaml) already present in the local model cache. The command runs just one new encoder on CPU with batch size eight. It verifies the fact fingerprint before reusing each score matrix. The JSON includes MRR@10, wrong-service counts and domain results for every style.

```sh
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --offline python -m experiments.controlled.controls results/controlled --output results/04/comparison.json
```

## Optional human collection (paused)

This optional protocol is outside the v2 roadmap. The existing FAQ collection stays separate. Its corpus has 1,961 documents, including 1,293 about tax and 597 about public schemes. A wider test needs its own searchable documents. Collect questions independently of the documents, then use a fixed corpus with permission to use each source. Never write answers to fit the test questions.

1. **Recruit writers.** Aim for 500 distinct needs across finance, healthcare services, education, travel, shopping, entertainment, technology, government services, support and everyday life. Target 50 per domain with at least three writers per domain. A starting plan is ten people contributing up to five per topic. Allow skips and recruit more people if needed. Never pad a shortfall with generated text.
2. **Collect privately.** Give each writer the standalone [offline sheet](../../experiments/multidomain/write.html) and the [writer rules](../TEST_SET_GUIDE.md). Give them no example questions or access to training material. Use one pseudonym per person. Keep submissions in the ignored data directory. A checked declaration records consent and authorship claims. Verify the people independently. Review for private details before importing. Automated filters cannot catch all identifying information.
3. **Import and audit.** Run the commands below from the checkout root. The importer checks consent, declarations, domains, duplicate text, common identifiers and tags. It records queries under `data/testset/multidomain/`. Repeated imports skip duplicates. Keep the original FAQ collection under `data/testset/` when cleaning training data. The cleaner protects both sets, including unanswered questions.
4. **Freeze and judge.** Check the domain assignments and duplicate needs. Freeze the questions before pooling answers. Use the existing [annotation workflow](../TEST_SET_GUIDE.md) with the separate data directory and independent corpus. Pool the same candidate depth per system, hide model identity, second-judge 10%, resolve disagreements and record unanswered needs separately. Freeze judgments before measuring results. Report coverage and unanswered rates by domain.
5. **Check eligibility.** The project gate requires at least 300 test questions, 150 held-out test questions, at least three writers and no writer above 60%. The raw target of 500 cannot guarantee these after splitting and judgment. Apply the full existing gate and keep the final test out of checkpoint selection.

```sh
uv run python -m experiments.multidomain.collect
uv run python -m experiments.multidomain.collect data/inbox/hinglish-submission.json
```

## Proposed v2 decision criteria

These engineering targets were chosen after inspecting v1 and before training v2. They are separate from the project's publication checks.

- **Development controls.** Reach at least 93.4% on chat, 95.0% on clean Hinglish, 85.6% on Roman Hindi and 95.4% on transpositions in the fictional FP32 test. Keep English and Hindi within one percentage point of the stronger checkpoint. Reduce wrong-service chat results to nine or fewer per 500. Review every domain that loses more than two points against the base.
- **External checks.** Match or exceed .7311 nDCG@10 and 17.58% designated first on the FP32 Hinglish benchmark. Keep Bharat at 93 correct out of 100 or better. These are development references because we have seen these tasks.
- **Final public evaluation.** Before tuning, reserve a fresh public retrieval task or untouched official test split with documented relevance labels. Check usage terms and training overlap. Include domains beyond government and support, starting with product search. Use separate development queries for checkpoint selection. Compare one selected checkpoint with base and v1 on identical inputs. Target +.02 absolute nDCG@10 over each on graded retrieval, with paired 95% intervals above zero. Report official task metrics and domain breakdowns where labels allow. Keep synthetic, translated and human-authored results separate. Limit claims to the tasks actually tested.
