# 14 · Generation and data quality checks

All runs were local, with two CPU threads, an unloaded-model preflight, memory/CPU checks, and automatic abort limits. No training was run. The 70-question Qwen 3.5 pilot used ten batches of seven with ten-second pauses. Maximum observed system CPU was 27.2%; minimum reported system memory-pressure free percentage was 58%. All 70 results remain pending review.

The post-run audit flagged 7 of 70 medical examples for possible passage or wording issues. Passing these rules does not establish clinical correctness, privacy, relevance, or absence of benchmark overlap. The source questions and generated wording are repetitive and skew toward rare conditions. Medical data is not ready for unsupervised use.

The support-data checks flagged 15,111 of 25,166 candidates for one or more possible issues such as requests for personal details, refusals, short responses or profanity. Rules overlap and are conservative; the remaining 10,055 are not automatically approved. An eight-item source inspection found additional incomplete or unsupported support responses.

Whole-sentence answer selection matched 101,421 of 107,675 context-based QA records; 6,254 need further review. A match confirms answer text occurs, not that the passage is relevant.

General-language generation remains a blocker. In a small eight-question general-knowledge test, outputs included changed meanings and one missing output field. An adjusted prompt still changed meanings. On eight Hindi assistant examples, generated wording dropped important qualifiers and changed a word's meaning; the source's English/Hindi versions also sometimes differ. Tests on a separate local LLM judge showed it accepted at least one incorrect paraphrase. Simple guardrails were improved to flag observed errors but do not reliably detect all semantic changes. Do not run large-scale generation or begin training based on these pilots; use an independently validated approach and review source/passage quality first. All raw and generated outputs stay local and are not training-approved.

## Subsequent checks

The 70-question medical pilot was audited again with question/passage checks: 7 of 70 were flagged. Unflagged rows are not verified. Support screening was expanded after an eight-item inspection revealed more requests for personal information; 15,111 of 25,166 were flagged. These heuristics can flag benign examples and miss bad ones.

A conservative, code-only method produces 5,536 template questions from medical material after source, passage and benchmark checks (`medical-template-review-v2.jsonl`). They use only two fixed patterns per question type, remain repetitive, and all require manual and medical review. An inspection of 15 examples found potentially mismatched or incomplete passages, which led to additional filters. None are approved for training.

Further small local tests found that adding context can cause answer leakage or introduce new facts. A stricter literal prompt performed better on eight new general-knowledge questions, but this sample is insufficient to establish quality. Hindi-to-Roman rewriting preserved most wording on eight examples, but some underlying English/Hindi source pairs represented different meanings. These sources cannot be assumed to align. The tested LLM reviewers missed a deliberately included meaning change. No full dataset generation has been started.

The subsequent 70-item general-knowledge pilot was generated in small monitored batches. A manual pass identified nine obvious meaning changes; the current automatic checks missed two of those. The prompt changed after the first two batches, so this is not a single frozen-prompt benchmark. Outputs remain in `general-eval70-review-v2.jsonl`, all requiring independent review. A Qwen 3.5 retest on eight known failures still produced mistakes and reached a minimum 31% system memory-pressure free reading, close to the automatic 30% stop limit. Further local model runs were stopped.

Source review also found PHINC pairs with incorrect time references, social handles or potentially sensitive content. It is not cleared merely because the basic privacy filter did not flag a row. A four-example comparison showed both the local LLM reviewer and the base embedding model could miss an incorrect duration rewrite. Do not use either as the sole correctness gate. The collected data is not ready for training, and a full generation run is blocked on a reliable quality-review method and safe resource headroom.
