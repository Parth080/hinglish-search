"""How people really type Hinglish, as numbers, and a check against them.

LLM-written queries come out too clean: in real chat "nhi" outnumbers "nahi", while
66 Claude-written queries held no "h", "kb" or "kese" at all. ``style_report`` turns
"too clean" into a numeric comparison, for the generator and for the test set.

The reference is MEDIQ v0.6.0 (Ayush Yadav, CC BY 4.0), real questions typed into a
chatbot at an Indian medical university. Only aggregate numbers are stored here,
never query text. This style check is its one job, and it is never used as prompt
examples. Two limits apply: it covers one institution, and its language labels were
written by an AI and not hand-checked.
"""

from __future__ import annotations

import csv
import io
import json
import statistics
import zipfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from hinglish_search.corpus.fetch import PoliteClient
from hinglish_search.paths import EXTERNAL_DIR
from hinglish_search.proxy.common import fetch_verified, require_counts
from hinglish_search.text import is_mixed_script, normalize, tokenize

REFERENCE_PATH = EXTERNAL_DIR / "mediq_tokens.json"
MEDIQ_URL = "https://zenodo.org/records/23082299/files/ProxyAyush/MEDIQ-v0.6.0.zip?download=1"
MEDIQ_SHA256 = "31a927b5388af87c9f491d719f7def15309e8a66e6369ed1ec9c4c897a65cafd"
MEDIQ_CSV = "ProxyAyush-MEDIQ-c8226fc/data/mediq_full.csv"
MEDIQ_DOI = "10.5281/zenodo.23082299"  # this version; the repo itself grows daily
REQUIRED_COLUMNS = {"question", "ai_language", "consent"}
EXPECTED_COUNTS = {"rows": 30587, "roman_rows": 10531, "roman_questions": 10287}

ROMAN_LABELS = frozenset({"hi-Latn", "hi-Latn-en"})
HINDI_LABELS = ROMAN_LABELS | {"hi", "hi-en"}
LONG_QUERY_WORDS = 10  # the schema's "long" tag starts here
COMPARED_NUMBERS = (
    "median_words",
    "ending_in_question_mark_share",
    "with_10_plus_words_share",
    "mixed_script_share",
)

# A chat form, then the longer spelling it shortens.
CHAT_FORMS: tuple[tuple[str, str], ...] = (
    ("nhi", "nahi"),
    ("h", "hai"),
    ("kb", "kab"),
    ("kre", "kare"),
    ("krna", "karna"),
    ("kese", "kaise"),
    ("kr", "kar"),
    ("krne", "karne"),
    ("rha", "raha"),
    ("tk", "tak"),
    ("pr", "par"),
    ("skta", "sakta"),
    ("skte", "sakte"),
    ("mjhe", "mujhe"),
    ("muje", "mujhe"),
)


def _share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _form_counts(forms: Mapping[str, int], short: str, long: str) -> dict:
    return {
        "short": forms[short],
        "long": forms[long],
        "short_share": _share(forms[short], forms[short] + forms[long]),
    }


def measure(texts: Iterable[str]) -> dict:
    """The style numbers for some texts. Only aggregates leave this function."""
    cleaned = [normalize(text) for text in texts]
    lengths = [len(text.split()) for text in cleaned]
    tokens = Counter(token for text in cleaned for token in tokenize(text))
    forms = {form: tokens[form] for pair in CHAT_FORMS for form in pair}
    total = len(cleaned)
    return {
        "texts": total,
        "tokens": sum(tokens.values()),
        "median_words": statistics.median(lengths),
        "ending_in_question_mark_share": _share(sum(t.endswith("?") for t in cleaned), total),
        "with_10_plus_words_share": _share(sum(n >= LONG_QUERY_WORDS for n in lengths), total),
        "mixed_script_share": _share(sum(is_mixed_script(t) for t in cleaned), total),
        "forms": forms,  # coverage.py reads this flat table
        "chat_forms": {
            f"{short}/{long}": _form_counts(forms, short, long) for short, long in CHAT_FORMS
        },
    }


def read_mediq_rows(archive: bytes) -> list[dict[str, str]]:
    """Read the MEDIQ table from its archive, checking columns and consent."""
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        text = zipped.read(MEDIQ_CSV).decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(text, newline="")))
    if not rows or not REQUIRED_COLUMNS <= rows[0].keys():
        raise ValueError(f"MEDIQ table lacks the columns {sorted(REQUIRED_COLUMNS)}")
    refused = sum(row["consent"] != "true" for row in rows)
    if refused:
        raise ValueError(f"{refused} MEDIQ rows have no recorded consent")
    return rows


def _unique_questions(rows: Iterable[Mapping[str, str]], labels: frozenset[str]) -> list[str]:
    return sorted({row["question"] for row in rows if row["ai_language"] in labels})


def build_reference(rows: Sequence[Mapping[str, str]], source: Mapping[str, str]) -> dict:
    """Aggregate MEDIQ into the reference. ``source`` records where it came from.

    Everything is measured on Roman Hindi questions except the mixed-script share.
    Most mixed-script questions carry a Devanagari label, so that share is taken
    over every Hindi-bearing question. The 1.46% quoted elsewhere divides by all
    questions, half of them English, which understates it beside Hinglish queries.
    """
    hindi_bearing = measure(_unique_questions(rows, HINDI_LABELS))
    return {
        "source": dict(source),
        **measure(_unique_questions(rows, ROMAN_LABELS)),
        "mixed_script_share": hindi_bearing["mixed_script_share"],
        "hindi_bearing_questions": hindi_bearing["texts"],
    }


def build(client: PoliteClient, path: Path = REFERENCE_PATH) -> dict[str, int]:
    """Fetch MEDIQ and write the aggregate reference."""
    page = fetch_verified(client, MEDIQ_URL, MEDIQ_SHA256)
    rows = read_mediq_rows(page.content)
    source = {
        "name": "MEDIQ v0.6.0",
        "doi": MEDIQ_DOI,
        "url": MEDIQ_URL,
        "sha256": MEDIQ_SHA256,
        "licence": "CC BY 4.0",
        "attribution": "Ayush Yadav, MEDIQ, 2026",
        "retrieved_on": page.fetched_at[:10],
    }
    reference = build_reference(rows, source)
    counts = {
        "rows": len(rows),
        "roman_rows": sum(row["ai_language"] in ROMAN_LABELS for row in rows),
        "roman_questions": reference["texts"],
        "hindi_bearing_questions": reference["hindi_bearing_questions"],
    }
    require_counts(counts, EXPECTED_COUNTS)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reference, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return counts


def style_report(texts: Sequence[str], reference_path: Path = REFERENCE_PATH) -> dict:
    """Compare texts with MEDIQ. Every number appears for both sides.

    Each entry holds ``texts`` and ``reference``. In ``chat_forms``, ``short_share``
    is short / (short + long), so 0.67 for "nhi/nahi" means two in three uses of the
    word took the chat form. It is None when neither form appears: that means no
    evidence, not a clean text.
    """
    if not texts:
        raise ValueError("style_report needs at least one text")
    seen = measure(texts)
    reference = json.loads(Path(reference_path).read_text(encoding="utf-8"))
    return {
        "n_texts": seen["texts"],
        **{name: {"texts": seen[name], "reference": reference[name]} for name in COMPARED_NUMBERS},
        "chat_forms": {
            pair: {"texts": counts, "reference": reference["chat_forms"][pair]}
            for pair, counts in seen["chat_forms"].items()
        },
    }
