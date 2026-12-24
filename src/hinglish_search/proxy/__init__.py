"""Independent checks that need no human test set, and the style reference.

Each proxy benchmark is built from data written for another purpose, so it can
check a result tonight. None of it can produce a publishable benchmark score:
the gate in ``testset.py`` refuses every set here, because no query was typed by
a person from their own need. Run everything with ``python -m hinglish_search.proxy``.
"""
