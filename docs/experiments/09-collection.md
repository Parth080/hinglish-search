# 09 · Candidate collection

Raw sources are in `data/external/candidates/`, ignored by Git. They are candidates, not approved training examples. Collection was limited to downloads and basic file checks; a common curation and benchmark-overlap pass remains pending.

| Source | Material collected | Version / SHA-256 | Reuse and review |
| --- | --- | --- | --- |
| [SQuAD](https://huggingface.co/datasets/rajpurkar/squad) | 87,599 English questions and Wikipedia passages in train parquet | revision `7b6d24c`; `ea7f52bac024f6b1bdc7aaa2a4ee302cba8c2fdc8d4a235cf18a9a5196b6175b` | CC BY-SA 4.0; check overlap with benchmarks, including shared source passages. |
| [PHINC](https://huggingface.co/datasets/LingoIITGN/PHINC) | 13,738 Hinglish/English social-media translation rows | revision `44b5471`; `325ba383cd6d73e0c3128885e2a79133e612ec03d18c8b55506d0b4b12ec68ed` | Card lists CC BY 4.0. Hold for original post rights, identifiers, privacy and quality review. |
| [Schema-Guided Dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) | Archive with 16,142 train dialogues across domains | commit `e852981ae34990f4358979625854259302feaa78`; `ff97a9ab52b4cc9f25e1a093c96431512465e8377f9a1f57dc710a10484d2188` | CC BY-SA 4.0; archive also includes dev/test and other material. Only separately verified training material may be considered. |
| [MedQuAD](https://github.com/abachaa/MedQuAD) | Medical QA archive, 11,274 XML files | master snapshot; `eda224484d394d6512c41ddf0239d216f9cf7da8665e72b501bc5bb3bfd16bf2` | CC BY 4.0 per source; some subsets omit answers for copyright reasons. Archive includes a test collection; keep it excluded. Check original source terms, medical quality and age. |

Previously collected: Bitext support and banking (52,417 source rows), and MASSIVE (11,514 aligned English–Hindi train pairs; see experiment 08). Units and purposes differ, and these are not counts of valid Hinglish retrieval pairs. The recorded SHA-256 values identify local downloads; they have not all been independently compared to publisher checksums. Raw PHINC and medical material must not be published or used before their review. Other domains, especially Indian-specific healthcare and education, remain underrepresented.

## Additional Hindi sources

| Source | Local count | SHA-256 | Notes |
| --- | ---: | --- | --- |
| [Hindi closed-domain QA](https://huggingface.co/datasets/HydraIndicLM/Hindi_Train_ClosedDomainQA) | 20,508 rows | `5be94029f87840b0304daa98e3a8a2b503a8ad8362bda750002a91b2b89e2b6b` | Hindi question, context and answer; fingerprint matched the publisher's LFS hash. |
| [Hindi ScienceQA](https://huggingface.co/datasets/model2me/scienceqa-multilingual-hindi) | 12,726 rows | `d6cd44b1000b5a07036fc84fe84ade3085c168f9064559e2bf41d9605212c2d9` | Translated science questions; original split and benchmark relationships must be resolved before use. Some examples need images. |
| [Hindi medical SFT](https://huggingface.co/datasets/AmareshHebbar/hindi-medical-sft) | 15,763 train rows | `77e9d8fd9bbf055022291fea6f240f567e6e34623031ca5d22d4545c622c6e23` | Fingerprint matched the publisher's LFS hash. Medical content and source provenance need review. |

The combined count is 230,407 rows, aligned pairs and dialogues, plus 11,274 medical XML files. These units cannot be treated as equivalent training samples; sources can overlap, and no common curation has been performed. Scientific and medical test material remains quarantined until split and overlap checks. Research use can still have source-specific conditions, so source information is retained.
