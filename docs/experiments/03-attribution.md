# Experiment 03 · What changed after fine-tuning?

14 December 2026 · We compared the frozen EmbeddingGemma 2 base with Hinglish v1, using the same inputs and ranking procedure. The strongest improvement was on short chat questions. V1 also confused service names more often. A single training run cannot tell us which examples or training choices produced either effect.

## A controlled test with fictional services

We wrote 25 policy questions across shopping, travel, learning, streaming and rentals. Each family has 20 fictional services with five policies each. Every service and policy combination has one answer in English, Hindi and Hinglish. The randomly assigned number in each answer stays the same across languages and is absent from the question. The task is to find the right service and policy. It does not test numerical reasoning.

Each of the 500 facts has six question variants. We search all 1,500 documents and count a first result as correct in any language. For rank metrics we use the best score for each fact across translations. The table gives first-place accuracy on 500 queries per row.

| Query style | Base FP32 | V1 FP32 | Base INT8 | V1 INT8 |
| --- | ---: | ---: | ---: | ---: |
| English | 96.6% | 99.4% | 97.4% | 99.4% |
| Hindi in Devanagari | 99.6% | 99.6% | 99.6% | 99.8% |
| Romanized Hindi | 85.6% | 82.0% | 83.4% | 78.8% |
| Clean Hinglish | 95.0% | 92.8% | 95.2% | 93.0% |
| Chat shorthand | 80.4% | 93.4% | 80.6% | 92.4% |
| Hinglish with one transposition | 95.4% | 94.2% | 95.4% | 93.4% |

The 3,000 questions reuse 25 underlying intents. We resampled paired results by intent, keeping the 20 services together, with 10,000 bootstrap draws and seed 13. The approximate 95% interval for the FP32 chat gain was +1.4 to +26.6 percentage points. For clean Hinglish the change was −4.2 to −0.6 points. These exploratory intervals describe variation across these templates. Chat wording changes vocabulary as well as spelling. Only the transposition test isolates one edit.

## Read two predictions

- For `Nyrnaro parcel kb ayega`, the base returned Nyrnaro's cancellation policy. V1 found the delivery policy.
- For `Xalvilo ek saath kitni screens par stream kar sakte hain?`, the base found Xalvilo's stream limit. V1 returned the limit for Xalzori.

On FP32 chat queries, v1 fixed 86 first results and lost 21. Wrong policies for the correct service fell from 89 to four. Wrong services rose from nine to 29. When we restricted candidates to the five policies of the known correct service, accuracy rose to 81.8% for the base and 99.2% for v1. This assumes perfect service identification. A real system must obtain that information from trusted metadata or resolve the name itself.

## What else might explain the gain?

- **Language choice.** On chat queries, FP32 accuracy improved even when we searched each language separately. English went from 78.0% to 87.6%, Hindi from 74.0% to 87.2% and Hinglish from 71.4% to 80.0%. With all languages available, the Hindi share of first results for clean Hinglish grew from 10.4% to 21.0%.
- **Name matching.** We also used one example per intent with every numeric value set to five. Removing the names from both sides left 25 candidates per language. Correct chat results rose from 15 to 20 in English, 17 to 19 in Hindi, 17 to 19 in Hinglish and 10 to 12 in transliterated Hindi. This small check cannot establish broad transfer.
- **Script preference.** For those same anonymous clean Hinglish queries, the base scored the correct Hindi document above its Roman transliteration 24 times out of 25. V1 did so 23 times. Both already favor Devanagari in this comparison.
- **Exposure.** We checked the original 7,504 training rows against the recorded hash. None contained the invented names or exact normalized branded passages. The project overlap filter flagged no branded or anonymous queries against training anchors. Pretraining data and semantic paraphrase exposure remain unknown.

## Cross-check on public data

We repeated [Experiment 02](02-public.md) on the same files and query IDs using full-precision checkpoints. Both used normalized Sentence Transformers vectors, CPU, four threads, batch size eight, a 2,048-token cap, and prompts checked against the INT8 manifests. No document exceeded the cap. We used the same evaluator and paired grouping as before.

| FP32 measure | Base | V1 |
| --- | ---: | ---: |
| Bharat correct first, 100 queries | 91% | 93% |
| Hinglish Retrieval Bench nDCG@10, 5,439 rows | .7184 | .7311 |
| nDCG@10 weighting each distinct query equally | .7137 | .7274 |
| Designated answer first | 17.58% | 16.86% |

The paired 95% interval for the Bharat change spans −3 to +7 percentage points. The Hinglish nDCG change spans +.0055 to +.0196 across 268 groups. Related passages can earn partial credit, and repeated questions can have conflicting targets. Graded ranking improved while designated first answers fell in both inference setups. The FP32 comparison shows that the pattern persists before quantization. Runtime and batching also differ between FP32 and INT8.

## Reproduce the fictional tests

Run from the checkout root with both local checkpoints and their corresponding `-int8` exports in `models/`. The generator uses seed 310. Output includes the facts, questions, score matrices, and summaries with first-place accuracy, MRR@10 and paired changes. The neutral probe prints counts in query style order. Generated queries also go to the local synthetic test registry for filtering future training data.

```sh
for mode in fp32 int8; do
  uv run python -m experiments.controlled.benchmark --mode "$mode"
  uv run python -m experiments.controlled.analyze --mode "$mode"
done
uv run python -m experiments.controlled.neutral
```

Use these findings to design training comparisons with plausible wrong answers from similar services. Reserve fresh human questions and unseen domains for final evaluation. These templates have already informed development.
