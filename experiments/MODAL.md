# Hinglish Search on Modal

Use only the `parth-abhang` profile and the existing `hinglish-search` app.
Prepare and inspect data locally. Modal is reserved for GPU work; its GPU
container also uses billed CPU and memory. Never activate a different profile.

## Embedding training smoke test

The prepared smoke test uses 24 training and 6 development pairs from HinGE.
It is only a pipeline test, not a representative model or a final benchmark.
The local builder and fixture tests do not run training.

The proposed Modal function is not yet deployed or tested on a GPU. It uses one
L4, one container, float32, batch size 4, six training steps, one epoch, no
automatic retries or schedules, a 600-second function timeout, and two seconds
of idle time before scaling to zero. It uses a local pre-staged base model and
offline loading. It verifies the weight hash and a save/reload embedding check.
The 10-minute GPU time is approximately $0.12 at the December 2026 L4 list rate;
CPU, memory, image building, storage, startup and other applicable charges may
be additional. A timeout is not an account spending cap. Check the shared
workspace's current usage and rates before running.

Before deployment, stage `models/embeddinggemma-2` from the workspace root at
`/embeddinggemma-2` in the existing `hinglish-search-models` Modal volume.
The local weight SHA-256 must be
`a0427f792854a07fa6804101db10de29fdc3d87901c85d7a1f8eed74f91bf803`.
The runner checks the remote file size before scheduling; the GPU function checks
the hash before loading. Copy only the required model files, never local review
notes. Volume upload, deployment and training require Modal and have not been run.

Deploy the existing app only:

```sh
env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET -u MODAL_ENVIRONMENT MODAL_PROFILE=parth-abhang modal deploy --profile parth-abhang experiments/modal_app.py
```

After staging and deployment, run `python -m experiments.modal_embedding_smoke`
in an environment with the Modal client. It checks the payload and the project
volume before submitting. Output is an experimental checkpoint and smoke metrics;
compare base, v1 and a later meaningful pilot on protected public benchmarks only
after the data and evaluation plan are ready. No independently verified quality
claim can be made from six development examples.
