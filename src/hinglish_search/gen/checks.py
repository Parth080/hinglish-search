"""Numbers that say whether generated queries look like real typing.

These replace the plan's "if they're too clean or formal, fix the prompt". Each
figure is compared to the reference, or to a limit in ``configs/generator.yaml``:

* Formal markers such as ``kripya``, which real users almost never type. In MEDIQ
  ``kripya`` and ``mahoday`` each appear once in 10,287 queries.
* Devanagari share, and how many queries end in a question mark.
* The length distribution, against the reference's.
* Spelling tables: how far each word's spellings sit from the reference's.
* Copying: how many of a query's tokens are also in its source document.
* Repeated openings: a share too high for many people's typing is the generator's
  habit, often copied from the prompt's example.

Copying is reported by document language. A Roman query shares few tokens with a
Devanagari document even when it copies the meaning, so Hindi documents would hide
copying if the two were averaged together.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Mapping, Sequence

from hinglish_search.gen.config import GeneratorConfig, Limits
from hinglish_search.proxy.style import REFERENCE_PATH, style_report
from hinglish_search.schema import Doc, TrainQuery
from hinglish_search.text import has_devanagari, is_mixed_script, tokenize

FORMAL_MARKERS = (
    "kripya",
    "krupya",
    "kripaya",
    "mahoday",
    "mahodaya",
    "shriman",
    "mahashay",
    "aadarniya",
    "nivedan",
    "prarthana",
    "anurodh",
    "hetu",
    "dwara",
    "avashyak",
    "aavashyak",
    "prapt",
    "prapti",
    "pradan",
    "uplabdh",
    "upalabdh",
    "sambandhit",
    "antargat",
    "dhanyavad",
    "dhanyawad",
    "kijiye",
    "kijie",
)
SHORT_TOKENS = 3
LONG_TOKENS = 10
COPIED_RUN_TOKENS = 4  # a shared run this long is a copied phrase, not a shared term
MIN_FAMILY_TOKENS = 5  # below this a family's table is noise, not a measurement
OPENING_TOKENS = 2
TOP_OPENINGS = 5


def formality(texts: Sequence[str]) -> dict[str, object]:
    """Share of queries with a formal marker, and how often each marker appears."""
    markers = set(FORMAL_MARKERS)
    found: Counter[str] = Counter()
    flagged = 0
    for text in texts:
        hits = markers & set(tokenize(text))
        flagged += bool(hits)
        found.update(hits)
    return {"share": flagged / len(texts), "by_marker": dict(found.most_common())}


def script_shares(texts: Sequence[str]) -> dict[str, float]:
    return {
        "mixed_script": sum(is_mixed_script(text) for text in texts) / len(texts),
        "any_devanagari": sum(has_devanagari(text) for text in texts) / len(texts),
    }


def length_summary(texts: Sequence[str]) -> dict[str, float]:
    lengths = sorted(len(tokenize(text)) for text in texts)
    deciles = statistics.quantiles(lengths, n=10) if len(lengths) > 1 else lengths * 9
    return {
        "median": statistics.median(lengths),
        "p10": deciles[0],
        "p90": deciles[8],
        "short_share": sum(size <= SHORT_TOKENS for size in lengths) / len(lengths),
        "long_share": sum(size >= LONG_TOKENS for size in lengths) / len(lengths),
    }


def spelling_table(
    texts: Sequence[str], families: Mapping[str, Mapping[str, int]]
) -> dict[str, dict[str, object]]:
    """For each word, how the queries spell it against the reference.

    ``distance`` is the total variation distance between the two tables: 0 means
    the same shares, 1 means no overlap. Families seen too rarely are left out.
    """
    tokens = Counter(token for text in texts for token in tokenize(text))
    table: dict[str, dict[str, object]] = {}
    for word, reference_counts in families.items():
        seen = sum(tokens[form] for form in reference_counts)
        if seen < MIN_FAMILY_TOKENS:
            continue
        reference_total = sum(reference_counts.values())
        observed = {form: tokens[form] / seen for form in reference_counts}
        expected = {form: count / reference_total for form, count in reference_counts.items()}
        table[word] = {
            "tokens": seen,
            "observed": observed,
            "reference": expected,
            "distance": sum(abs(observed[form] - expected[form]) for form in expected) / 2,
        }
    return table


def mean_spelling_distance(table: Mapping[str, Mapping[str, object]]) -> float | None:
    """Mean family distance, weighted by how often each family appears."""
    total = sum(entry["tokens"] for entry in table.values())
    if not total:
        return None
    return sum(entry["tokens"] * entry["distance"] for entry in table.values()) / total


def top_openings(texts: Sequence[str]) -> list[tuple[str, float]]:
    """The commonest ways queries begin, with their share of all queries."""
    openings = Counter(" ".join(tokenize(text)[:OPENING_TOKENS]) for text in texts)
    return [(text, count / len(texts)) for text, count in openings.most_common(TOP_OPENINGS)]


def _runs(tokens: Sequence[str]) -> set[tuple[str, ...]]:
    """Every run of ``COPIED_RUN_TOKENS`` consecutive tokens."""
    size = COPIED_RUN_TOKENS
    return {tuple(tokens[start : start + size]) for start in range(len(tokens) - size + 1)}


def copying(rows: Sequence[TrainQuery], docs: Mapping[str, Doc]) -> dict[str, dict[str, float]]:
    """Token overlap between each query and its source, by document language."""
    doc_tokens = {doc_id: tokenize(f"{doc.title} {doc.text}") for doc_id, doc in docs.items()}
    doc_vocabulary = {doc_id: set(tokens) for doc_id, tokens in doc_tokens.items()}
    doc_runs = {doc_id: _runs(tokens) for doc_id, tokens in doc_tokens.items()}

    overlaps: dict[str, list[float]] = {}
    copied: Counter[str] = Counter()
    for row in rows:
        lang = docs[row.doc_id].lang
        query = tokenize(row.text)
        vocabulary = set(query)
        shared = vocabulary & doc_vocabulary[row.doc_id]
        overlaps.setdefault(lang, []).append(len(shared) / max(len(vocabulary), 1))
        copied[lang] += bool(_runs(query) & doc_runs[row.doc_id])
    return {
        lang: {
            "queries": len(values),
            "mean_overlap": statistics.fmean(values),
            "copied_phrase_share": copied[lang] / len(values),
        }
        for lang, values in sorted(overlaps.items())
    }


def _compare_with_reference(texts: Sequence[str]) -> dict | None:
    """``proxy.style``'s side-by-side table. Its reference file is built separately."""
    return style_report(texts, REFERENCE_PATH) if REFERENCE_PATH.exists() else None


def realism_report(
    rows: Sequence[TrainQuery], docs: Mapping[str, Doc], config: GeneratorConfig
) -> dict[str, object]:
    """Every realism number for a set of rows."""
    if not rows:
        raise ValueError("no rows to check")
    texts = [row.text for row in rows]
    table = spelling_table(texts, config.style_noise.families)
    return {
        "rows": len(rows),
        "formality": formality(texts),
        "script": script_shares(texts),
        "question_mark_share": sum(text.rstrip().endswith("?") for text in texts) / len(texts),
        "length": length_summary(texts),
        "spelling": table,
        "spelling_distance": mean_spelling_distance(table),
        "copying": copying(rows, docs),
        "openings": top_openings(texts),
        "reference": config.reference.model_dump(),
        "style_report": _compare_with_reference(texts),
    }


def find_problems(report: Mapping, limits: Limits) -> list[str]:
    """Every way the report misses its limits. An empty list means it passes."""
    problems: list[str] = []

    def check(name: str, value: float, low: float | None, high: float | None) -> None:
        if (low is not None and value < low) or (high is not None and value > high):
            problems.append(f"{name} is {value:.3f}, limits are {low} to {high}")

    length = report["length"]
    formal = report["formality"]["share"]
    mixed = report["script"]["mixed_script"]
    question_marks = report["question_mark_share"]
    check("formal share", formal, None, limits.max_formal_share)
    check("mixed-script share", mixed, None, limits.max_mixed_script_share)
    check("question-mark share", question_marks, None, limits.max_question_mark_share)
    check("median tokens", length["median"], limits.min_median_tokens, limits.max_median_tokens)
    check("short share", length["short_share"], limits.min_short_share, limits.max_short_share)
    check("long share", length["long_share"], limits.min_long_share, None)
    opening, share = report["openings"][0]
    check(f"share opening with {opening!r}", share, None, limits.max_opening_share)

    if report["spelling_distance"] is None:
        problems.append("no family appeared often enough to compare spellings")
    else:
        check("spelling distance", report["spelling_distance"], None, limits.max_spelling_distance)

    for lang, entry in report["copying"].items():
        copied = entry["copied_phrase_share"]
        check(f"copied phrase share ({lang})", copied, None, limits.max_copied_phrase_share)
        check(f"mean overlap ({lang})", entry["mean_overlap"], None, limits.max_mean_overlap)
    return problems
