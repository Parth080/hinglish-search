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
