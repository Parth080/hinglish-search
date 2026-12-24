"""AI4Bharat Xlit: Hindi words with the Roman spellings people gave for them.

Licence: CC BY 4.0. Credit it wherever the training data is described: "Xlit -
Transliteration Dataset by Story Weaver & AI4Bharat". Per its repo the data was
"annotated with the help of native language users". This is the only external
spelling source used for training. Dakshina stays out: it is eval only, see
docs/DECISIONS.md.

Xlit is good for rarer Hindi words. Used raw it damages queries, so five filters
apply, each from reading its effect on real generated queries:

* About 4% of keys end in a halant. These are bad spellings of English words, such
  as ``बोओक्स्``, and they give forms no one types.
* A Roman form claimed by two Hindi words may mean either one, so swapping it could
  change the meaning of a query.
* Spellings must differ in vowels only. Hinglish spelling varies there, while a new
  consonant makes a new word: ``padega`` (will have to) is not ``padhega`` (will read),
  and ``hoga`` is not ``honga``.
* Forms that spell out every vowel, like ``jaanakaaree`` for ``jankari``, are too far.
* English words are left alone. Xlit romanizes the Devanagari spelling of loanwords,
  giving ``dakument`` for document and ``states`` for status. A user typing the
  English word never types those. ``english_vocabulary`` finds such words in the
  corpus's own English documents.
"""

from __future__ import annotations

import json
import re
import zipfile
from collections import Counter
from collections.abc import Collection, Iterable
from pathlib import Path

from hinglish_search.corpus.fetch import PoliteClient
from hinglish_search.paths import EXTERNAL_DIR
from hinglish_search.proxy.common import fetch_verified
from hinglish_search.schema import Doc, doc_to_text
from hinglish_search.text import tokenize

XLIT_URL = (
    "https://github.com/AI4Bharat/IndicNLP-Transliteration/releases/download/DATA/"
    "Hindi_Xlit_dataset.zip"
)
XLIT_SHA256 = "d199e4ad97f93eb737dbd0a882bf95dedc3c44ccdce5d8f0bd979ea37aa8c80e"
XLIT_PATH = EXTERNAL_DIR / "xlit_hindi.zip"
XLIT_MEMBERS = ("HiEn_ann1_train.json", "HiEn_ann1_valid.json", "HiEn_ann1_test.json")

HALANT = "\u094d"
_VOWELS = re.compile("[aeiou]")
MIN_FORM_CHARS = 4  # shorter forms collide with common words
MAX_EDITS = 2


def fetch_xlit(client: PoliteClient, path: Path = XLIT_PATH) -> Path:
    """Download the Hindi file once, and check it is the file we reviewed."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fetch_verified(client, XLIT_URL, XLIT_SHA256).content)
    return path


def edit_distance(first: str, second: str) -> int:
    """Levenshtein distance."""
    previous = list(range(len(second) + 1))
    for row, left in enumerate(first, start=1):
        current = [row]
        for column, right in enumerate(second, start=1):
            current.append(
                min(previous[column] + 1, current[-1] + 1, previous[column - 1] + (left != right))
            )
        previous = current
    return previous[-1]


def read_words(path: Path = XLIT_PATH) -> dict[str, set[str]]:
    """Every Hindi word with its Roman forms, across the file's three splits."""
    words: dict[str, set[str]] = {}
    with zipfile.ZipFile(path) as archive:
        for member in XLIT_MEMBERS:
            for word, forms in json.loads(archive.read(member)).items():
                words.setdefault(word, set()).update(form.lower() for form in forms)
    return words


def english_vocabulary(docs: Iterable[Doc]) -> frozenset[str]:
    """Every token in the corpus's English documents."""
    return frozenset(
        token for doc in docs if doc.lang == "en" for token in tokenize(doc_to_text(doc))
    )


def _is_respelling(form: str, other: str) -> bool:
    """True when two spellings could be the same word typed differently."""
    return (
        form != other
        and form[0] == other[0]
        and _VOWELS.sub("", form) == _VOWELS.sub("", other)
        and edit_distance(form, other) <= MAX_EDITS
    )


def build_variants(
    words: dict[str, set[str]], english_words: Collection[str] = ()
) -> dict[str, tuple[str, ...]]:
    """Map each usable Roman form to its near spellings of the same Hindi word."""
    owners = Counter(form for forms in words.values() for form in forms)
    variants: dict[str, tuple[str, ...]] = {}
    for word, forms in words.items():
        if word.endswith(HALANT):
            continue
        usable = sorted(
            form
            for form in forms
            if owners[form] == 1 and len(form) >= MIN_FORM_CHARS and form.isascii()
        )
        for form in usable:
            near = tuple(other for other in usable if _is_respelling(form, other))
            if near and form not in english_words:
                variants[form] = near
    return variants


def load_variants(
    path: Path = XLIT_PATH, english_words: Collection[str] = ()
) -> dict[str, tuple[str, ...]]:
    return build_variants(read_words(path), english_words)
