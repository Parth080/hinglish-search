# Small cross-domain review

A source-linked review sample contains 50 examples each from medical, general knowledge, banking, and support. It excludes selected earlier pilot and benchmark source groups. This is a review sample, not evidence that the eventual dataset is balanced or free of benchmark overlap.

The assistant reviewed all 200 source questions and passages. Decisions: 77 apparently responsive (43 medical, 34 general), 5 partial, 18 ambiguous, 85 needing grounding, and 15 rejected. Banking and support answers often assume unspecified company policies or services. The 77 responsive candidates are saved separately in `data/train/code-clean-v2/small-pilot-responsive.jsonl`. All 200 remain unapproved for training. Responsive means only that the passage appears to address the question; it does not establish correctness, currency, privacy, benchmark independence, or suitability of a generated query. Medical content still needs qualified review.

A local Qwen 3.5 test generated Hinglish for four reviewed general questions. One changed a question about a temperature value into a question about time. The quality checks were extended to flag this particular change, but cannot guarantee meaning is preserved. All four remain unapproved and require independent review.

During that four-question test the macOS memory-pressure free reading reached 40%, so the guard was tightened: start at 55% or higher and stop below 40%; CPU stop is above 85%. This reading measures system memory pressure, not unused physical RAM. No large model run or training was performed. Further generation requires adequate laptop headroom and notification before a large run.

## Preserve-terms prompt test

A different prompt keeps important English nouns and technical terms while translating the question frame. Qwen 3.5 generated four new general questions. An assistant review found no obvious meaning change in this tiny batch, but one question was awkward and all remain unapproved pending independent review. This is not a controlled comparison and cannot establish that the prompt is better or safe for scale. Peak CPU was 21.9% and the minimum macOS memory-pressure free reading was 52%; the monitored run stayed above the 40% stop threshold. Inputs and output are recorded locally as `preserve-terms-pilot-input.json` and `preserve-terms-pilot-output.json`.
