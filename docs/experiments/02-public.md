# Experiment 02 · Independent retrieval checks

14 December 2026 · Both deployed INT8 models were frozen before we downloaded these benchmarks. We used no external queries for training or model selection. We also tested word BM25 and IBM Granite 107M as controls.

## Roman queries against Hindi passages

On [Bharat's cross-script task](https://huggingface.co/datasets/eulogik/bharat-retrieval-benchmark), each of 100 Roman-script questions has one designated Hindi passage among 100 candidates.

| System | Correct first | Correct in top five | MRR@10 |
| --- | ---: | ---: | ---: |
| Word BM25 | 0 | 0 | .0000 |
| Granite | 46 | 66 | .5376 |
| EmbeddingGemma 2 | 94 | 99 | .9630 |
| Hinglish v1 | 94 | 99 | .9664 |

V1 fixed five first-place errors and introduced five. For instance, the passage about work hours moved from tenth to first, while the domicile passage fell from first to seventh. The paired 95% interval for the top-1 change was −6 to +6 percentage points. Both models scored well here. We cannot distinguish them reliably on this sample. Word BM25 drops results without matching terms, which makes cross-script search especially difficult.

As a separate check, we changed only the query field to the supplied Devanagari version. The base retrieved 100 correct answers first and v1 retrieved 99. This small check does not establish broad Hindi retention. The alternate wording may also differ beyond script.

## Hinglish queries against mixed-language documents

[Hinglish Retrieval Bench](https://huggingface.co/datasets/rahul27474/hinglish-retrieval-bench) contains 5,439 synthetic query rows and 3,626 passages. Each query has a designated passage (grade 2) and can have several related passages (grade 1). We use **nDCG@10** as the main score. It rewards a designated answer three times as much as a related answer at the same rank, discounts lower positions, and divides by the best possible score for that query. MRR and standard top-1 count either grade as relevant.

| System | nDCG@10 | MRR@10 | Related or designated first | Designated first |
| --- | ---: | ---: | ---: | ---: |
| Word BM25 | .4054 | .6746 | 58.74% | 11.18% |
| Granite | .5520 | .8214 | 75.91% | 14.47% |
| EmbeddingGemma 2 | .7173 | .9157 | 86.71% | 17.98% |
| Hinglish v1 | **.7311** | **.9183** | **87.26%** | 16.47% |

**V1 improved the top ten while losing some first-place precision.** Its paired nDCG gain was .0138 with a 95% interval of [.0071, .0205]. The MRR change of .0026 had an interval of [−.0073, .0124]. The designated passage gained first place 412 times and lost it 494 times. That net loss of 82 is −1.51 percentage points [−2.45, −0.56]. These are benchmark labels. A human might prefer a different relevant passage.

### Where the ranking changed

The fine-tuned model put a passage containing Devanagari first on 2,645 queries, up from 807. The first result switched toward Devanagari 1,882 times and away from it 44 times. The counts were unchanged when the threshold rose from one to twenty Devanagari characters.

| Designated passage | Queries | Base → v1 nDCG@10 | Designated first, base → v1 |
| --- | ---: | ---: | ---: |
| Contains Devanagari | 1,671 | .6653 → .7362 | 154 → 367 |
| No Devanagari | 3,768 | .7403 → .7288 | 824 → 529 |

The 213 extra designated hits in the first group did not offset the 295 lost in the second. This exploratory breakdown measures script, not language. The second group can contain English and Roman Hinglish. Topic and wording could also differ between groups. To investigate the cause, build a separate development set where the same meaning appears in several scripts. Score the same queries against each script separately, then against the mixed index. Use independently sourced examples for training.

### Sensitivity checks

- Giving each distinct wording equal weight yielded .7129 → .7272 nDCG. Dropping repeated strings entirely yielded .7104 → .7253 across 3,810 rows. Designated top-1 still fell from 19.82% to 18.14% on those rows.
- Removing all five flagged Hinglish rows yielded .7172 → .7311 nDCG. Removing the single Bharat flag left both models at 93 of 99 correct first.
- The three query variants per target averaged 3.8, 6.8 and 12.4 words. In that order, nDCG changed by +.0148, +.0109 and +.0157. These are correlated views of the same passages.

## Why the answer labels matter

Of 4,356 distinct question strings, 546 recur with different designated answers. Those repeated strings represent 1,629 rows. A search model sees the same input each time. Even an ideal deterministic ranker using query text alone could match the designated first answer on at most 80.09% of the rows. That ceiling applies only to strict first place. The benchmark does not provide independent human judgments of every answer.

We therefore report both the original scoring and two checks. Equal-text scoring averages nDCG within each exact question string and then across strings. The unique-only check drops every repeated string. Neither method replaces the published task.

## Integrity and reproducibility

- The downloaded files matched the local SHA-256 manifest and Hub Git blob hashes. The ONNX files matched both export manifests. No document was truncated by either ONNX model.
- The 7,504 training queries matched the original run hash. No exact normalized query matched, and no normalized external passage matched a training positive or negative. The near-copy filter flagged one Bharat row and five Hinglish rows. These checks cannot rule out semantic paraphrases or exposure during model pretraining.
- We resampled paired scores by group with replacement 10,000 times using seed 13. Bharat had 100 groups. Hinglish had 268 groups defined by identical sets of relevant document IDs. Each draw preserves all query variants and weights each row equally. Fourteen repeated strings cross group boundaries, so the intervals are approximate.
- All external files, ranks and individual scores stay outside version control. Use a checkout with the two export folders available. The commands pin the dataset revisions and save query text to the local training leak filter. Re-run data cleaning in that same checkout before any new training.

```sh
uv run python -m hinglish_search.eval.public bharat \
  models/embeddinggemma-2-int8 models/eg2-hinglish-v1-int8 \
  --revision 4eb8fd252e3d3f8c1e1ec5c0c318e61a8e146d7c
uv run python -m hinglish_search.eval.public hinglish \
  models/embeddinggemma-2-int8 models/eg2-hinglish-v1-int8 \
  --revision f5045ccc718d39cdcf92994efd9cff43a24be8d3
```

For already downloaded files, replace `--revision COMMIT` with `--local PATH` pointing to the corresponding dataset root. The CLI reports the deployed models' scores and per-text diagnostics. The control models, resampling and Devanagari check were separate analyses.
