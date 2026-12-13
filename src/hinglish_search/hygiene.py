"""Keeping training data honest: dedupe it, and keep it away from the test set.

Leakage is the biggest risk in this project. If a training query is a respelling
of a test query, the score measures memory, not understanding. A candidate counts
as a leak when, against any test query, it has:

* the same normalized text, or
* the same sound-alike key with spaces removed, so "kese" matches "kaise" and
  "pancard" matches "pan card", or
* high overlap between sound-alike token sets, which catches reordered words, or
* high character n-gram similarity, which catches smaller edits and mixed script.

The filter only ever removes training rows. Test queries influence nothing else.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from hinglish_search.schema import TrainQuery
from hinglish_search.text import normalize, phonetic_tokens

DEFAULT_JACCARD = 0.8
DEFAULT_CHAR_COSINE = 0.85


@dataclass(frozen=True)
class Leak:
    train_index: int
    test_index: int
    reason: str  # exact | phonetic | token_overlap | char_similarity
    score: float


def _keyed(texts: Sequence[str]) -> list[str]:
    return [" ".join(phonetic_tokens(text)) for text in texts]


def find_leaks(
    train_texts: Sequence[str],
    test_texts: Sequence[str],
    jaccard: float = DEFAULT_JACCARD,
    char_cosine: float = DEFAULT_CHAR_COSINE,
) -> list[Leak]:
    """Find training texts too close to a test text.

    Each training text appears at most once, under the first check that caught
    it, in the order: exact, phonetic, token overlap, character similarity.
    """
    if not train_texts or not test_texts:
        return []

    leaks: dict[int, Leak] = {}

    exact = {normalize(text): index for index, text in enumerate(test_texts)}
    for train_index, text in enumerate(train_texts):
        match = exact.get(normalize(text))
        if match is not None:
            leaks[train_index] = Leak(train_index, match, "exact", 1.0)

    train_keys = _keyed(train_texts)
    test_keys = _keyed(test_texts)
    phonetic = {key.replace(" ", ""): index for index, key in enumerate(test_keys) if key}
    for train_index, key in enumerate(train_keys):
        squashed = key.replace(" ", "")
        if train_index not in leaks and squashed in phonetic:
            leaks[train_index] = Leak(train_index, phonetic[squashed], "phonetic", 1.0)

    # Token overlap. Intersections come from a sparse product, so only pairs
    # that share a token cost anything.
    vectorizer = CountVectorizer(binary=True, token_pattern=r"\S+", lowercase=False)
    vectorizer.fit(list(train_keys) + list(test_keys))
    if vectorizer.vocabulary_:
        train_matrix = vectorizer.transform(train_keys)
        test_matrix = vectorizer.transform(test_keys)
        train_sizes = np.asarray(train_matrix.sum(axis=1)).ravel()
        test_sizes = np.asarray(test_matrix.sum(axis=1)).ravel()
        overlap = sparse.coo_matrix(train_matrix @ test_matrix.T)
        for row, column, shared in zip(overlap.row, overlap.col, overlap.data):
            train_index, test_index = int(row), int(column)
            if train_index in leaks:
                continue
            union = train_sizes[train_index] + test_sizes[test_index] - shared
            score = float(shared / union) if union else 0.0
            if score >= jaccard:
                leaks[train_index] = Leak(train_index, test_index, "token_overlap", score)

    # Character similarity on the raw normalized text.
    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    all_vectors = tfidf.fit_transform(
        [normalize(text) for text in train_texts] + [normalize(text) for text in test_texts]
    )
    train_vectors = all_vectors[: len(train_texts)]
    test_vectors = all_vectors[len(train_texts) :]
    similarity = sparse.coo_matrix(train_vectors @ test_vectors.T)
    for row, column, score in zip(similarity.row, similarity.col, similarity.data):
        train_index, test_index = int(row), int(column)
        if train_index not in leaks and score >= char_cosine:
            leaks[train_index] = Leak(train_index, test_index, "char_similarity", float(score))

    return [leaks[index] for index in sorted(leaks)]


def filter_leaks(
    rows: Sequence[TrainQuery],
    test_texts: Sequence[str],
    jaccard: float = DEFAULT_JACCARD,
    char_cosine: float = DEFAULT_CHAR_COSINE,
) -> tuple[list[TrainQuery], list[Leak]]:
    """Drop training rows that leak. Returns the kept rows and what was caught."""
    leaks = find_leaks([row.text for row in rows], test_texts, jaccard, char_cosine)
    removed = {leak.train_index for leak in leaks}
    kept = [row for index, row in enumerate(rows) if index not in removed]
    return kept, leaks


def dedupe_training(
    rows: Sequence[TrainQuery], doc_groups: Mapping[str, str]
) -> tuple[list[TrainQuery], dict[str, int]]:
    """Remove repeats and ambiguous queries from training data.

    * The same text for the same answer group is kept once. Spelling variants
      are different text, so they survive; they are the point of the data.
    * The same text pointing at different answer groups is dropped everywhere.
      A contrastive loss would otherwise be told both that the pairing is right
      and that it is wrong.
    """
    answers: dict[str, set[str]] = {}
    for row in rows:
        group = doc_groups.get(row.doc_id, row.doc_id)
        answers.setdefault(normalize(row.text), set()).add(group)

    kept: list[TrainQuery] = []
    seen: set[str] = set()
    repeats = 0
    ambiguous = 0
    for row in rows:
        key = normalize(row.text)
        if len(answers[key]) > 1:
            ambiguous += 1
            continue
        if key in seen:
            repeats += 1
            continue
        seen.add(key)
        kept.append(row)
    return kept, {"repeats": repeats, "ambiguous": ambiguous, "kept": len(kept)}
