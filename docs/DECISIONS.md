# Training and evaluation decisions

## Retrieval quality

Score MRR@10, nDCG@10 and top-1 accuracy. Credit equivalent English and Hindi answers once per group. Report the English-only and Hindi-only indexes separately to reveal language regressions. Track unjudged results and assess questions without answers separately using a threshold chosen on development data.

Keep linked pages together when splitting documents. Hold out the full DGCA source. Choose checkpoints on development queries and reserve the final test split for the selected model. The primary comparison uses test queries with relevant held-out documents and a paired bootstrap interval.

## Training data

The v1 corpus spans Income Tax, PIB, RBI FAME, CPGRAMS and DGCA. Tax and policy documents dominate. Review each source's terms before training or redistributing text. Preserve attribution and snapshot dates.

The local Ollama generator keeps training examples separate from commercial evaluation APIs. V1 used Sarvam-M with independent Qwen3.5 and Gemma 4 judgments. Both had to accept a question. Spelling variation draws on Xlit by Story Weaver and AI4Bharat. MEDIQ provides aggregate style checks. Cleaning filters near duplicates against available evaluation queries. Repeat this check when new evaluation sets arrive.

The default generator configuration uses Qwen3.5. The v1 run used an explicit generator override. The current pipeline also enforces a 256-token training cap that the original processor ignored. A fresh run will differ from v1.

## Model and deployment

EmbeddingGemma 2 and GeeVec Lite performed similarly in initial pilots. V1 used EmbeddingGemma 2. Training uses float32 and cached multiple negatives ranking loss with mini-batches to limit memory use. Review model terms including the Gemma Prohibited Use Policy before distribution.

Cohere is excluded from the benchmark configuration. Use open weights only for negative mining. Validate ONNX quantization against the original model and report latency with the tested hardware and thread count.
