# Hinglish Search on Modal

Use the `parth-abhang` profile only. The single deployed app is `hinglish-search`.
Do not change the machine's active profile or use token/environment overrides.

Deploy the app with:

```sh
env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET -u MODAL_ENVIRONMENT MODAL_PROFILE=parth-abhang modal deploy --profile parth-abhang experiments/modal_app.py
```

For the bounded science-data check, use a Python environment with the Modal client:

```sh
python -m experiments.modal_science_check
```

The check sends question text, hints, and choices to Modal, compares cloud and local
counts, and does not save the input there. It does not establish question quality or
approve training data. The app currently uses CPU only, has no schedule, allows one
container, times out after 30 seconds, and scales to zero when idle. No data volume or
GPU job has been set up. Image building and compute can still incur charges; billing
may be delayed. A generation or training job needs a separate bounded design and
cost estimate before a large run.

## Experimental Qwen pilot

The code for a four-question pilot is prepared, but its deployment was rejected
because Modal requires a payment method for T4 GPUs. The deployed app therefore
still contains only the CPU science check. The failed deployment created an empty
`hinglish-search-models` volume. The model has not been downloaded and the GPU
pilot has not run or been validated end to end.

Once GPU access is enabled, deploy using the command above. The pilot downloads
the 6.6 GB Qwen 3.5 9B Q4 model to a project volume using CPU first, then runs
up to four questions on one T4. The GPU function has a five-minute timeout, one
container, and no retries or schedule. At Modal's listed T4 rate of $0.54/hour,
five minutes of GPU time is about $0.045; CPU, memory, image building, storage,
and any other applicable charges are extra. The timeout is not a billing cap.
The volume can incur ongoing storage charges. Check current prices before use.
Results are saved locally and remain unapproved for training.

```sh
python -m experiments.modal_qwen_pilot prepare
python -m experiments.modal_qwen_pilot run
```
