# Hinglish Search on Modal

Use only the `parth-abhang` profile and the single app `hinglish-search`.
Run preparation on the laptop; use Modal only for GPU work. A GPU container
also needs CPU and memory, which Modal bills separately.

The four-question Qwen 3.5 pilot uses one T4, one container, no retries or
schedule, and a five-minute GPU-function timeout. It scales to zero after use.
At the December 2026 listed T4 rate of $0.54/hour, five minutes of GPU time is
about $0.045, plus CPU, memory and other applicable charges. This timeout is not
a billing cap. The model volume can incur storage charges; check current prices
and the shared workspace's usage before running.

Stage the pinned 6.6 GB model locally with a bandwidth cap and hash checks:

```sh
python experiments/stage_qwen_model.py
```

Upload its `blobs` and `manifests` directories to the matching paths in the
`hinglish-search-models` volume using `modal volume put --profile parth-abhang`.
Set `MODAL_PROFILE=parth-abhang` and remove token and environment overrides.
Deploy only the existing app:

```sh
env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET -u MODAL_ENVIRONMENT MODAL_PROFILE=parth-abhang modal deploy --profile parth-abhang experiments/modal_app.py
```

Then invoke `python -m experiments.modal_qwen_pilot run` using an environment
with the Modal client. Inputs are checked against locally recorded holds. Outputs
are saved locally for review and are not approved for training. This pilot must
be validated end to end before scaling it up.
