# 07 · Bitext review sample audit

The existing review sample contains 527 English requests across 53 source/intent buckets. This is a diagnostic review, not a training dataset. The source record references were checked against the CSV instructions; 0 differed.

Simple overlapping flags for manual review:

- 230 responses contain a double-brace placeholder.
- 90 mention an order, account, card, transaction, tracking or reference number or ID.
- 18 questions mention one of Amex, Amazon, Visa, Mastercard or PayPal.
- 13 responses contain fewer than 40 words.

These counts are heuristic, can overlap, and do not establish whether an example is invalid. Placeholders can appear in otherwise useful text; short responses may be good or may merely ask for more information. The brand list is incomplete. Review whether each passage answers its specific request, remove or replace fictional placeholders without changing meaning, and reject account-specific confirmations and context-dependent material. Retain source references and license terms. Generate or review Hinglish only after acceptable positives are identified, then rerun query and passage leakage checks. No benchmark content was added to training and no model was run.

## Review queue

`python -m experiments.pilot.review` joins `review.jsonl` to the two local CSVs after verifying their published fingerprints. It checks the question, intent, source record and sample fingerprint, then writes `data/external/candidates/bitext/review-queue.jsonl`. Each row retains its source reference and original response, carries heuristic review flags, and starts with `review_status: pending`. The queue is ignored by Git and is not a training dataset. The command refuses to overwrite an existing queue so review work is not lost. To produce a fresh queue, move or rename the existing file first.

The next step is to judge whether each response answers the precise request and whether the resulting passage can be reused safely. A flag is a prompt to inspect, not an automatic decision. Passage approval, Hinglish adaptation, negative selection and benchmark leakage checks remain pending.

## Initial review

Codex individually reviewed 30 responses: 20 banking requests about card activation and international use, and 10 support requests about cancelling an order. Decisions and item-specific reasons are stored in the local queue. Of these, 25 need a rewritten or independently grounded passage, and five source responses were rejected. The rejected responses include requests for card security codes, a malformed answer, payment troubleshooting in place of cancellation guidance, and an answer that only asks for an order number. Rejection concerns the response, not necessarily the question. None of the 30 has been approved for training. This small sample covers only three intents and should not be generalized to the whole dataset.
