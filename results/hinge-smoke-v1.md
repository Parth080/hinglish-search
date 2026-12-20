# Hinglish embedding training smoke test

The purpose of this run was to verify a short GPU training and checkpoint-reload
path. It is not the final v2 model and was not evaluated on public benchmarks.

- Base: text-only `google/embeddinggemma-2`, pinned revision
  `f9972ac22e696a105c482202646979e33e4b5a1e`.
- Data: 24 training and 6 separate development pairs from HinGE, selected by
  assistant inspection. They are parallel sentences, not a representative set
  of search questions, and have not been independently validated.
- Training: one L4, float32, batch size 4, sequence limit 128, six steps; the
  8,192-token serving limit was restored before saving.
- The run completed with finite loss 0.0126. Peak reserved GPU memory was
  5,188,354,048 bytes. The saved model was reloaded and two embeddings matched.
- On the six-pair development set, MRR@10 was 1.0 both before and after
  training. BM25 also scored 1.0. This smoke set is too small and easy to support
  any conclusion about model improvement.

The checkpoint is kept in the private Hugging Face project repository under
`models/experimental/hinge-smoke-v1`. Model weights have SHA-256
`74f12de16e3cb8506b8fefe51bf6008b2ad7dac34c9a946579c831c81244aeef`.
