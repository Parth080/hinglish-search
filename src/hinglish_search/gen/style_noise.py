"""Give LLM queries the spelling habits of real typing.

LLMs write ``nahi`` and ``kaise``. People type ``nhi`` and ``kese``. In MEDIQ ``nhi``
outnumbers ``nahi`` 504 to 243, while LLM output holds almost no such forms. Respellings
here are attested rather than invented, because rule-made ones have been seen to hurt
dense models:

* Chat spellings. Each word in a family is redrawn from the reference counts for
  that family, so the output's spelling table converges on the reference no matter
  what the LLM wrote. There is no rate to tune, only counts to trust.
* Xlit swaps for rarer words (CC BY 4.0, see ``xlit.py``).
* Light typos, at most one per query, as a phone keyboard makes them.

Dakshina is never used here: it is eval only.

Each row gets its own random stream from the seed, the document and the text. The
result therefore depends on neither row order nor which other rows are present, so
adding documents later leaves earlier noised rows unchanged.

Each input row gives one output row. Keeping the clean original beside it would
pull the table back toward LLM spelling and make the reference unreachable: ``nhi``
needs a 67% share, which is impossible if half the rows must stay clean.

Run this before ``clean.py``: a respelled query can land on a test query, and only
the leak filter can catch that.
"""

from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hinglish_search.gen.config import NoiseConfig
from hinglish_search.schema import TrainQuery

_LATIN_WORD = re.compile(r"[A-Za-z]+")

VARIANT_TAG = "spelling_variant"
TYPO_TAG = "typo"

MIN_TYPO_CHARS = 5
_NEIGHBOURS = {
    "a": "qsz", "b": "vgn", "c": "xdv", "d": "sfe", "e": "wrd", "f": "dgr", "g": "fht",
    "h": "gjy", "i": "uok", "j": "hku", "k": "jli", "l": "ko", "m": "nj", "n": "bmh",
    "o": "ipl", "p": "ol", "q": "wa", "r": "etf", "s": "adw", "t": "ryg", "u": "yij",
    "v": "cbf", "w": "qes", "x": "zcs", "y": "tuh", "z": "xas",
}  # fmt: skip


@dataclass(frozen=True)
class NoiseRules:
    seed: int
    spellings: Mapping[str, tuple[tuple[str, ...], tuple[int, ...]]]  # form -> (forms, counts)
    variants: Mapping[str, tuple[str, ...]]  # Roman form -> near spellings from Xlit
    xlit_swap_rate: float
    typo_rate: float
    question_mark_keep_rate: float


def build_rules(config: NoiseConfig, variants: Mapping[str, tuple[str, ...]]) -> NoiseRules:
    """Index the families by every spelling that may be rewritten.

    A form can sit in two families, or be a real word that only looks like a
    spelling, so the config's ``target_only`` forms are produced but never read.
    Lowercase ``fir`` is why: it respells ``phir``, but in an Indian query it is
    usually a police report.
    """
    spellings: dict[str, tuple[tuple[str, ...], tuple[int, ...]]] = {}
    for word, counts in config.families.items():
        table = (tuple(counts), tuple(counts.values()))
        for form in counts:
            if form in config.target_only:
                continue
            if form in spellings:
                raise ValueError(f"{form} is in two families, the second is {word}")
            spellings[form] = table
    return NoiseRules(
        seed=config.seed,
        spellings=spellings,
        variants=variants,
        xlit_swap_rate=config.xlit_swap_rate,
        typo_rate=config.typo_rate,
        question_mark_keep_rate=config.question_mark_keep_rate,
    )


def _follow_case(original: str, replacement: str) -> str:
    return replacement.capitalize() if original[0].isupper() else replacement


def _respell(word: str, rules: NoiseRules, rng: random.Random) -> str:
    """Redraw one word. Acronyms such as PAN or ITR are never touched."""
    if word.isupper() and len(word) > 1:
        return word
    lowered = word.lower()
    table = rules.spellings.get(lowered)
    if table is not None:
        forms, counts = table
        return _follow_case(word, rng.choices(forms, weights=counts)[0])
    near = rules.variants.get(lowered)
    if near and rng.random() < rules.xlit_swap_rate:
        return _follow_case(word, rng.choice(near))
    return word


def _slip(word: str, rng: random.Random) -> str:
    """One phone-keyboard mistake. First letters are safe: people rarely miss those."""
    position = rng.randrange(1, len(word) - 1)
    letter = word[position]
    kind = rng.choice(("drop", "double", "swap", "neighbour"))
    if kind == "drop":
        return word[:position] + word[position + 1 :]
    if kind == "double":
        return word[:position] + letter + word[position:]
    if kind == "swap":
        return word[:position] + word[position + 1] + letter + word[position + 2 :]
    return word[:position] + rng.choice(_NEIGHBOURS[letter]) + word[position + 1 :]


def _add_typo(text: str, rng: random.Random) -> str:
    """Slip on one long lowercase word, or leave the text alone if there is none."""
    words = [
        match
        for match in _LATIN_WORD.finditer(text)
        if match.group().islower() and len(match.group()) >= MIN_TYPO_CHARS
    ]
    if not words:
        return text
    chosen = rng.choice(words)
    return text[: chosen.start()] + _slip(chosen.group(), rng) + text[chosen.end() :]


def noise_text(text: str, rules: NoiseRules, rng: random.Random) -> tuple[str, bool, bool]:
    """Respell one query. Returns the text, and whether spelling or a typo changed it."""
    respelled = _LATIN_WORD.sub(lambda match: _respell(match.group(), rules, rng), text)
    spelling_changed = respelled != text
    if respelled.endswith("?") and rng.random() >= rules.question_mark_keep_rate:
        respelled = respelled.rstrip("? ")
    with_typo = _add_typo(respelled, rng) if rng.random() < rules.typo_rate else respelled
    return with_typo, spelling_changed, with_typo != respelled


def noise_rows(rows: Sequence[TrainQuery], rules: NoiseRules) -> list[TrainQuery]:
    """One noised row per input row. Changed rows say so in their style."""
    noised: list[TrainQuery] = []
    for row in rows:
        rng = random.Random(f"{rules.seed}|{row.doc_id}|{row.style}|{row.text}")
        text, spelling_changed, typo_added = noise_text(row.text, rules, rng)
        tags = [row.style]
        if spelling_changed:
            tags.append(VARIANT_TAG)
        if typo_added:
            tags.append(TYPO_TAG)
        noised.append(row.model_copy(update={"text": text, "style": "+".join(tags)}))
    return noised
