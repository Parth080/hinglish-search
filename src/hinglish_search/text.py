"""Text handling shared by BM25, the leakage check and the annotator.

The token pattern matters. Python's ``\\w`` does not match Devanagari vowel signs
or the virama (they are combining marks, not letters), so a plain ``\\w+`` shreds
"आधार" into pieces and quietly ruins any Hindi keyword search. The pattern below
keeps those marks inside the token and treats the danda as punctuation.
"""

from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"))
_TOKEN = re.compile(r"[\wऀ-ॣ०-ॿ]+")
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LATIN = re.compile(r"[A-Za-z]")

_ASPIRATES = str.maketrans({"w": "v", "z": "j", "q": "k", "c": "k", "y": "i"})


def normalize(text: str) -> str:
    """Canonical form for comparing text: NFKC, case-folded, single-spaced."""
    cleaned = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    return " ".join(cleaned.casefold().split())


def tokenize(text: str) -> list[str]:
    """Split into word tokens across Latin and Devanagari."""
    return _TOKEN.findall(normalize(text))


def has_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI.search(text))


def is_mixed_script(text: str) -> bool:
    """True when a query uses both Latin letters and Devanagari."""
    return bool(_DEVANAGARI.search(text)) and bool(_LATIN.search(text))


def phonetic_key(token: str) -> str:
    """Fold a Roman Hinglish spelling to a rough sound-alike key.

    Hinglish has no standard spelling, so "kaise", "kese" and "kaisey" must look
    the same to the leakage check. The fold joins common spelling swaps, drops
    aspiration marks and doubled letters, then keeps the first letter and the
    remaining consonants. It is deliberately aggressive: a false match only
    removes one training query, while a miss lets a test query leak.

    Non-Latin tokens pass through unchanged.
    """
    if not token.isascii():
        return token
    folded = token.lower()
    folded = folded.replace("chh", "C").replace("ch", "C")
    folded = folded.replace("ph", "f").replace("sh", "s")
    for aspirated, plain in (
        ("kh", "k"),
        ("gh", "g"),
        ("bh", "b"),
        ("dh", "d"),
        ("th", "t"),
        ("jh", "j"),
    ):
        folded = folded.replace(aspirated, plain)
    folded = folded.translate(_ASPIRATES)
    if not folded:
        return folded
    head, tail = folded[0], re.sub(r"[aeiou]", "", folded[1:])
    return re.sub(r"(.)\1+", r"\1", head + tail)


def phonetic_tokens(text: str) -> list[str]:
    """The sound-alike key of every token in a text."""
    return [phonetic_key(token) for token in tokenize(text)]
