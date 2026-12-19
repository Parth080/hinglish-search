# Grounded banking and consumer-help source candidates

19 December 2026. Official Indian sources identified for a future, source-linked review set:

- [RBI Financial Awareness Messages](https://rbi.org.in/commonperson/images/FAME202426022024.pdf): banking and deposit insurance education, including account and safety information.
- [Department of Financial Services: banking](https://www.financialservices.gov.in/banking): overview of banking products, services, and deposit insurance.
- [National Consumer Helpline: about](https://www.consumerhelpline.gov.in/public/about): what the helpline does and how it handles grievances.
- [National Consumer Helpline: consumer rights](https://consumerhelpline.gov.in/public/consumerrights): consumer rights information.

These are source leads, not collected training examples. They cover general banking and consumer help, not the policies of a particular business. Before use, capture source text with dates and provenance, check current accuracy, screen for benchmark overlap, and review relevance. Rules and service details can change. No candidate is approved for training.

## Eight-item source-linked pilot

The assistant drafted eight question-and-passage pairs (four banking, four consumer-help) in `data/train/code-clean-v2/official-source-pilot.jsonl`, using paraphrases of official RBI, DICGC and National Consumer Helpline material. These are assistant-authored examples, not extracted source passages or independently checked financial/legal advice. All are held for independent review, freshness, provenance, reuse terms, and benchmark-overlap review. Exact-string and phonetic comparisons against 24,843 protected query strings found no matches; this does not rule out paraphrases or passage overlap. The NCH about page states that copying from the portal requires prior approval; do not treat this pilot as cleared for redistribution. Banking and consumer information can change.

## Source and medical triage review

A second assistant pass compared the eight official-source candidates against their sources: six were supported, one was a partial answer, and one original RBI page was inaccessible although a narrower RBI circular corroborated its central claim. This is not independent review: the same assistant drafted the examples. Decisions and reasons are recorded in `official-source-pilot-review.jsonl`; all remain unapproved.

A simple keyword triage of the 43 medical passages previously marked apparently responsive found 11 treatment questions, 9 possible time-sensitive claims, 5 mentions of urgent or vulnerable-patient contexts and 3 numerical medical claims (categories overlap and rules can miss cases). Results are in `medical-responsive-triage.jsonl`. These are prioritization flags, not medical judgments; all 43 still require clinician and freshness review.
