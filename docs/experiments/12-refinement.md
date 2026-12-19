# 12 · Passage matching refinement

Checked 6,303 previously unmatched examples using normalized answer text and a conservative case-insensitive match. Found 54 more answer-containing passages; 6,249 remain unmatched. A match establishes only text presence, not semantic correctness. Many unmatched Hindi answers appear to be independently phrased rather than literal spans; they remain for review, not automatic approval.

The local LLM pilot was authorized but not run: `top` reported 46 GB used on a 48 GB system (including 13 GB compressed), and no numeric temperature sensor was available. The generation test in `experiments/pilot/qwen_small_test.py` is prepared but unexecuted. No model training was performed. Tests cover Unicode, case and absent answers.
