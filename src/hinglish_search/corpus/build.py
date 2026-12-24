"""Turn raw source files into the corpus: clean, group and split.

Two kinds of closeness matter, and they do different jobs:

* An answer group joins documents that are the same answer: translations and
  near-copies. Scoring treats a group as one answer, so the bar is strict.
* A split component joins everything that could teach the model about something
  else: all documents on one page, all members of an answer group, and pages
  that share a similar question or answer. The split is decided per component.

Splitting per document looks fine but is not. Replaying that rule on the real
pages left 98% of "held-out" documents sharing a page with training documents, so
held-out scores would not have proved the model generalizes.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from hinglish_search.paths import CORPUS_DIR, CORPUS_RAW_DIR, DOCS_PATH
from hinglish_search.schema import Doc, doc_to_text, read_jsonl, write_jsonl
from hinglish_search.text import normalize

MIN_TEXT_CHARS = 40
NEAR_DUPLICATE_COSINE = 0.9  # same answer: joins an answer group
LINK_QUESTION_COSINE = 0.8  # similar question: joins pages for the split only
LINK_ANSWER_COSINE = 0.9  # similar answer: joins pages for the split only
HELDOUT_FRACTION = 0.2
OVERSHOOT = 1.25  # a domain's held-out share may exceed its target by this factor
SPLIT_SALT = "hinglish-search-corpus-v1"


class _DisjointSet:
    def __init__(self, items: Iterable[str]) -> None:
        self._parent = {item: item for item in items}

    def find(self, item: str) -> str:
        while self._parent[item] != item:
            self._parent[item] = self._parent[self._parent[item]]
            item = self._parent[item]
        return item

    def union(self, first: str, second: str) -> None:
        root_first, root_second = self.find(first), self.find(second)
        if root_first != root_second:
            # The smaller id wins, so ids do not depend on input order.
            low, high = sorted((root_first, root_second))
            self._parent[high] = low


def _similar_pairs(texts: Sequence[str], threshold: float) -> list[tuple[int, int]]:
    """Index pairs whose character n-gram cosine reaches the threshold."""
    if len(texts) < 2:
        return []
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    vectors = vectorizer.fit_transform(normalize(text) for text in texts)
    similarity = cosine_similarity(vectors, dense_output=False).tocoo()
    return [
        (int(row), int(column))
        for row, column, score in zip(similarity.row, similarity.col, similarity.data)
        if row < column and score >= threshold
    ]


def drop_unusable(docs: Sequence[Doc]) -> tuple[list[Doc], dict[str, int]]:
    """Remove stubs and exact repeats, in a stable order."""
    kept: list[Doc] = []
    seen: set[str] = set()
    too_short = repeats = 0
    for doc in sorted(docs, key=lambda item: item.doc_id):
        if len(doc.text.strip()) < MIN_TEXT_CHARS:
            too_short += 1
            continue
        key = normalize(doc_to_text(doc))
        if key in seen:
            repeats += 1
            continue
        seen.add(key)
        kept.append(doc)
    return kept, {"too_short": too_short, "exact_repeats": repeats}


def assign_groups(docs: Sequence[Doc], threshold: float = NEAR_DUPLICATE_COSINE) -> list[Doc]:
    """Join translations and near-duplicates into answer groups.

    Translations are joined through ``pair_key``. Near-duplicates are found with
    character n-gram similarity, so they join within a script. Joining is
    transitive: if A is close to B and B to C, all three share a group.
    """
    if not docs:
        return []

    sets = _DisjointSet(doc.doc_id for doc in docs)

    by_pair: dict[str, str] = {}
    for doc in docs:
        if doc.pair_key:
            if doc.pair_key in by_pair:
                sets.union(by_pair[doc.pair_key], doc.doc_id)
            else:
                by_pair[doc.pair_key] = doc.doc_id

    texts = [doc_to_text(doc) for doc in docs]
    for first, second in _similar_pairs(texts, threshold):
        sets.union(docs[first].doc_id, docs[second].doc_id)

    return [doc.model_copy(update={"group_id": sets.find(doc.doc_id)}) for doc in docs]


def find_links(
    docs: Sequence[Doc],
    question_threshold: float = LINK_QUESTION_COSINE,
    answer_threshold: float = LINK_ANSWER_COSINE,
) -> list[tuple[str, str]]:
    """Document pairs similar enough to keep on one side of the split.

    This is looser than an answer group, because "How do I file ITR-1?" and
    "How do I file ITR-2?" are different answers that would still teach each
    other. Questions and answers are compared separately, because a shared
    answer can hide behind different questions and the reverse.
    """
    pairs = {
        (docs[first].doc_id, docs[second].doc_id)
        for first, second in _similar_pairs([doc.title for doc in docs], question_threshold)
    }
    pairs |= {
        (docs[first].doc_id, docs[second].doc_id)
        for first, second in _similar_pairs([doc.text for doc in docs], answer_threshold)
    }
    return sorted(pairs)


def split_components(docs: Sequence[Doc], links: Sequence[tuple[str, str]] = ()) -> dict[str, str]:
    """Map each doc id to its component: same page, same group, or linked."""
    sets = _DisjointSet(doc.doc_id for doc in docs)
    first_on_page: dict[str, str] = {}
    first_in_group: dict[str, str] = {}
    for doc in docs:
        sets.union(first_on_page.setdefault(doc.url, doc.doc_id), doc.doc_id)
        if doc.group_id:
            sets.union(first_in_group.setdefault(doc.group_id, doc.doc_id), doc.doc_id)
    for first, second in links:
        sets.union(first, second)
    return {doc.doc_id: sets.find(doc.doc_id) for doc in docs}


def _order_key(component: str, salt: str) -> bytes:
    return hashlib.sha256(f"{salt}:{component}".encode()).digest()


def assign_splits(
    docs: Sequence[Doc],
    heldout_sources: Sequence[str] = (),
    fraction: float = HELDOUT_FRACTION,
    salt: str = SPLIT_SALT,
    links: Sequence[tuple[str, str]] = (),
) -> list[Doc]:
    """Decide each component's side of the split.

    * A component touching a held-out source is ``heldout_source``, including its
      documents from other sources. Otherwise a copy could teach the model the
      "unseen" source.
    * Within each domain, other components are visited in a stable hashed order
      and held out until the domain reaches its target share. A plain hash would
      not work: with only about a hundred components of very different sizes, the
      held-out share could land far from the target.
    * Everything else is ``train``.
    """
    unknown = [doc.doc_id for doc in docs if doc.group_id is None]
    if unknown:
        raise ValueError(f"assign_groups must run first; {len(unknown)} documents have no group")

    component_of = split_components(docs, links)
    members: dict[str, list[Doc]] = {}
    for doc in docs:
        members.setdefault(component_of[doc.doc_id], []).append(doc)

    blocked = {
        component
        for component, items in members.items()
        if any(item.source_id in set(heldout_sources) for item in items)
    }

    by_domain: dict[str, list[str]] = {}
    for component, items in members.items():
        if component in blocked:
            continue
        domains = Counter(item.domain for item in items)
        # Most documents wins. Ties go to the earliest name, to stay deterministic.
        domain = min(domains, key=lambda name: (-domains[name], name))
        by_domain.setdefault(domain, []).append(component)

    held: set[str] = set()
    for domain in sorted(by_domain):
        components = sorted(by_domain[domain], key=lambda item: _order_key(item, salt))
        target = fraction * sum(len(members[item]) for item in components)
        taken = 0
        for component in components:
            size = len(members[component])
            if taken >= target:
                break
            if taken + size <= target * OVERSHOOT:
                held.add(component)
                taken += size

    def side(doc: Doc) -> str:
        component = component_of[doc.doc_id]
        if component in blocked:
            return "heldout_source"
        return "heldout" if component in held else "train"

    return [doc.model_copy(update={"split": side(doc)}) for doc in docs]


@dataclass(frozen=True)
class BuildReport:
    documents: int
    groups: int
    components: int
    largest_component_share: float
    dropped: dict[str, int]
    by_source: dict[str, int]
    by_domain: dict[str, int]
    by_language: dict[str, int]
    by_split: dict[str, int]
    by_domain_and_split: dict[str, dict[str, int]]


def _describe(
    docs: Sequence[Doc], dropped: dict[str, int], component_of: dict[str, str]
) -> BuildReport:
    sizes = Counter(component_of.values())
    domain_split: dict[str, Counter] = {}
    for doc in docs:
        domain_split.setdefault(doc.domain, Counter())[str(doc.split)] += 1
    return BuildReport(
        documents=len(docs),
        groups=len({doc.group_id for doc in docs}),
        components=len(sizes),
        largest_component_share=max(sizes.values()) / len(docs) if docs else 0.0,
        dropped=dropped,
        by_source=dict(sorted(Counter(doc.source_id for doc in docs).items())),
        by_domain=dict(sorted(Counter(doc.domain for doc in docs).items())),
        by_language=dict(sorted(Counter(doc.lang for doc in docs).items())),
        by_split=dict(sorted(Counter(str(doc.split) for doc in docs).items())),
        by_domain_and_split={
            domain: dict(sorted(counts.items())) for domain, counts in sorted(domain_split.items())
        },
    )


def check_split_integrity(docs: Sequence[Doc], links: Sequence[tuple[str, str]] = ()) -> None:
    """Raise if any page, answer group or link crosses the split."""
    sides: dict[str, set[str]] = {}
    for doc in docs:
        sides.setdefault(f"group {doc.group_id}", set()).add(str(doc.split))
        sides.setdefault(f"page {doc.url}", set()).add(str(doc.split))
    broken = sorted(name for name, values in sides.items() if len(values) > 1)
    if broken:
        raise ValueError(f"{len(broken)} items straddle the split, first few: {broken[:5]}")

    split_of = {doc.doc_id: doc.split for doc in docs}
    crossing = [pair for pair in links if split_of[pair[0]] != split_of[pair[1]]]
    if crossing:
        raise ValueError(f"{len(crossing)} links straddle the split, first few: {crossing[:5]}")


def build_corpus(
    sources: Sequence[str],
    heldout_sources: Sequence[str] = (),
    raw_dir: Path = CORPUS_RAW_DIR,
    docs_path: Path = DOCS_PATH,
    report_path: Path = CORPUS_DIR / "build_report.json",
) -> BuildReport:
    """Build ``docs.jsonl`` from the named sources' raw files."""
    missing = [name for name in heldout_sources if name not in sources]
    if missing:
        raise ValueError(f"held-out sources are not in the build: {missing}")

    raw: list[Doc] = []
    for name in sources:
        raw.extend(read_jsonl(Path(raw_dir) / f"{name}.jsonl", Doc))

    cleaned, dropped = drop_unusable(raw)
    grouped = assign_groups(cleaned)
    links = find_links(grouped)
    built = assign_splits(grouped, heldout_sources, links=links)
    check_split_integrity(built, links)
    write_jsonl(docs_path, built)

    report = _describe(built, dropped, split_components(built, links))
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps(report.__dict__, indent=2) + "\n", encoding="utf-8")
    return report
