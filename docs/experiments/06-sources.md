# Experiment 06 · Training data and reuse terms

14 December 2026 · Source review for the 25,000-pair pilot

**Decision.** Start with a small, intent-balanced sample of support and banking questions. Add aligned Hindi commands and independently written Hinglish queries. Keep a record of the language, authoring method and original source for each pair. The current 800 synthetic examples remain separate. The two Bitext files are available locally for review. Their rows have not entered training.

## What the sources actually provide

| Source and evidence | Available material | Proposed use and constraints |
| --- | --- | --- |
| [Bitext customer support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | 26,872 English training rows, 27 intents | Support and e-commerce. Select order, delivery, return and account examples. Count each once across domains. Replace template replies with reviewed answer passages and exclude unresolved placeholders. |
| [Bitext retail banking](https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset) | 25,545 English training rows, 26 intents | Banking service requests. Remove mock account details and transactional confirmations. Use fictional support policies for anything dependent on a particular bank. |
| [Amazon MASSIVE](https://huggingface.co/datasets/AmazonScience/massive/blob/main/README.md) | 11,514 train utterances per locale including hi-IN and en-US | Travel, music and everyday commands. Join by source ID on train only. Check intent and slots because localization can change entities. Use translation alignment as an auxiliary task. Keep dev and test out. |
| [Google Schema-Guided Dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) and [split counts](https://huggingface.co/datasets/google-research-datasets/schema_guided_dstc8) | 16,142 English train dialogues | Travel, entertainment and local services. Pair self-contained requests with service or intent descriptions. Discard context-dependent turns. Keep related turns together. Review share-alike obligations separately. |
| [PHINC](https://huggingface.co/datasets/LingoIITGN/PHINC) and [original paper](https://aclanthology.org/2020.wnut-1.7/) | 13,738 Hinglish–English social-media translation pairs | Candidate for natural spelling and everyday speech. Hold pending review of original post rights, identifiers, URLs, sensitive text and quality. A translation is useful for alignment but does not establish that a passage answers a question. |
| [Python tutorial](https://docs.python.org/3/tutorial/) and [license](https://docs.python.org/3/license.html) | English explanatory prose under PSF License 2 | Technology and programming education only. Pin a version, retain notices, document changes, and write independent student questions. Additional education coverage is still needed. |
| [NHS website terms](https://www.nhs.uk/our-policies/terms-and-conditions/) | Selected UK service information under the [Open Government Licence](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) with exclusions | Healthcare administration only. Hold until per-page exclusions, attribution and freshness conditions are checked. Keep UK context explicit. Prefer independent Indian administrative material for the primary corpus. |
| [CPGRAMS policy](https://pgportal.gov.in/Home/WebsitePolicies) | Existing local grievance FAQs, 18 train documents | Government services. The site specifies accurate reproduction, prominent acknowledgment and third-party exclusions. Retain original passages and write independent queries. Recheck terms before adaptation or release. |

These source counts have different units. Two language versions of one command count as one aligned pair at most. The published Bitext counts describe rows before deduplication. They do not measure distinct answers or Hinglish coverage.

## License decisions

- Both Bitext cards specify [CDLA-Sharing 1.0](https://cdla.dev/sharing-1-0/). Keep the original and transformed data separate from the code. Retain provider credits, license and change records. Check sections 1 and 3 before sharing any data. The agreement distinguishes computational results from data and excludes outputs containing more than a minimal portion of the data from its definition of results. Review the actual artifact before distributing it.
- MASSIVE and the PHINC card list [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Preserve creator attribution, source, license link and changes. The card alone does not resolve underlying third-party rights.
- Google's dialogue repository specifies [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep any adaptation separate and review share-alike requirements before distribution.
- Defer [Samanantar](https://huggingface.co/datasets/ai4bharat/samanantar) and the [trilingual Hinglish corpus](https://huggingface.co/datasets/debajyotimaz/trilingual-hinglish-corpus). Their cards specify noncommercial conditions. This is a conservative choice to keep future reuse options open.
- Reserve all benchmark sources for evaluation. In particular, do not import shopping queries, their glosses, judgments or Amazon ESCI products into the training pool. The Amazon MASSIVE command dataset is a separate source.

## First sampling experiment

1. Profile the two Bitext CSVs. Cap the first review at ten distinct requests per intent, up to 530 total. Exclude conflicting labels, boilerplate, identifiers and responses requiring account access. Group by meaning and source before generating variants.
2. Write or review Hinglish variants against the intended passage. Preserve names, negation, dates and amounts. Label these as newly authored. Keep English controls. Avoid sampling several equally valid replies as negatives for each other.
3. Check the existing public evaluation registries, passages and near duplicates before admitting examples. Repeat when the shopping corpus arrives. Retain one source ID, original record reference, source hash, license, domain and transformation log per row.
4. Review the first batch before increasing volume. The existing FAQ snapshot has 1,534 train documents, including 1,019 tax and 473 public-scheme documents. Restrict their share to avoid repeating v1's domain imbalance. Do not use the 23 held-out air-travel documents to fill a quota.

## Local verification

The [support CSV](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/blob/main/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv) and [banking CSV](https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset/blob/main/bitext-retail-banking-llm-chatbot-training-dataset.csv) publish SHA-256 values. The [profiler](../../experiments/pilot/sources.py) checks those exact hashes, expected row counts and four shared fields. It reports missing values, distinct normalized requests, conflicting intent labels and counts per intent. All downloads and summaries stay under the ignored `data/external/candidates/bitext/` directory.

From an installed checkout, run the following to fetch the two files sequentially, about 45 MB combined. Each file is capped at 32 MiB. Omit `--download` for offline checks of the same filenames.

```sh
uv run --offline python -m experiments.pilot.sources --download
```

The offline option applies to dependency resolution. The explicit download flag allows the profiler to fetch missing CSVs. This command does not run any model. Both local files passed SHA-256, row-count and field checks. Support had 24,274 distinct normalized questions and banking had 25,090. Neither file had missing request, intent or response fields or conflicting intent labels for an identical normalized request within the file. A local review sample retained 527 English questions across 53 source and intent combinations. The query filter screened 783 candidates against 24,880 protected strings and flagged none. Passage review, language adaptation and final eligibility are pending.
