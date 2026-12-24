"""The versioned prompt that turns one document into Hinglish search queries.

Four rules shape this file:

* Queries start from the user's need, not the document's words. The reply opens
  with a ``situation`` line so the model steps away from the text before it writes.
* The worked examples are invented and sit outside the corpus's topics. They hold no
  benchmark query and no MEDIQ text, because either would teach training data to
  look like the test. ``clean.py`` checks them against the real query sets, and it
  also removes any row that echoes one.
* Models copy an example's phrasing even when told not to: with a single example,
  its "bhaiya ne bola tha" opened query after query. So each document gets one
  example from a pool, and no one habit spreads across the data.
* Any change to the prompt needs a new ``PROMPT_VERSION``. Rows record the version,
  and a test pins the text to it, so one run cannot silently mix two prompts.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from pydantic import BaseModel, Field, create_model

from hinglish_search.schema import Doc, doc_to_text

PROMPT_VERSION = "v1"

MAX_DOC_CHARS = 2000  # a few documents are huge; the opening says what they are about


@dataclass(frozen=True)
class Style:
    name: str  # a tag from schema.QUERY_TAGS
    count: int
    brief: str


STYLES: tuple[Style, ...] = (
    Style("roman_hindi", 2, "4 to 7 words, Hindi in English letters, except names like PAN"),
    Style("code_mixed", 2, "4 to 7 words, Hindi mixed with the everyday English words Indians use"),
    Style("short", 1, "2 or 3 words only, like keywords"),
    Style("long", 2, "10 to 14 words, saying what happened to them"),
    Style("casual", 1, "4 to 7 words, as you would text a friend, not starting with bhai or yaar"),
    Style("mixed_script", 1, "4 to 7 words in English letters, with exactly one Hindi-script word"),
)

EXAMPLES: tuple[dict[str, str | list[str]], ...] = (
    {
        "situation": "A student paid a year of gym fees, then moved to a new city.",
        "roman_hindi": ["gym chhodne par paise milenge kya", "shehar badla gym fees ka kya"],
        "code_mixed": ["membership beech me cancel ho sakti", "annual plan ka paisa return hoga"],
        "short": ["gym fees wapsi"],
        "long": [
            "poore saal ki fees di thi ab doosre shehar aa gaya",
            "counter wale paise dene se mana kar rahe hain do mahine hi gaya",
        ],
        "casual": ["gym chhod du to paise gaye"],
        "mixed_script": ["gym की fees return milegi kya"],
    },
    {
        "situation": "A man's new mixer stopped working and the shop will not replace it.",
        "roman_hindi": ["naya mixer do din me kharab", "dukaandaar badal ke nahi de raha"],
        "code_mixed": ["warranty me repair free hota hai", "bill kho gaya warranty claim kaise"],
        "short": ["mixer kharab warranty"],
        "long": [
            "teen din pehle mixer liya tha ab chal hi nahi raha",
            "online order kiya tha box phek diya return option nahi dikh raha",
        ],
        "casual": ["mixer ka paisa doob gaya bhai"],
        "mixed_script": ["mixer की warranty kitne din"],
    },
    {
        "situation": "A college student lost a library book and is afraid of the fine.",
        "roman_hindi": ["library ki kitab kho gayi", "kitab der se di jurmana kitna"],
        "code_mixed": ["lost book ka fine kitna", "exam se pehle library clearance kaise"],
        "short": ["library book fine"],
        "long": [
            "semester khatam hone wala hai aur library card bhi nahi mil raha",
            "dost ne meri id se kitab li thi wapas nahi kar raha",
        ],
        "casual": ["kitab hi kho gayi yaar"],
        "mixed_script": ["library की book ka fine kitna"],
    },
    {
        "situation": "A tenant's housing society will not give him a parking spot.",
        "roman_hindi": ["society gaadi khadi nahi karne de rahi", "kirayedaar ka parking par haq"],
        "code_mixed": ["tenant parking charge alag lagta hai", "society complaint kaise kare"],
        "short": ["society parking rule"],
        "long": [
            "do saal se yahi gaadi laga raha hu ab secretary mana kar raha",
            "makan malik bolta hai parking free hai par society paisa maang rahi",
        ],
        "casual": ["roz parking ki ladai se tang"],
        "mixed_script": ["parking का charge dena zaroori hai"],
    },
)

SYSTEM_PROMPT = (
    "You help build a search engine for ordinary people in India. You imagine a real "
    "person and write what they type into a search box on a cheap phone. "
    "You reply with JSON only."
)

USER_PROMPT = """Here is one help document.

<document>
{document}
</document>

Think of a real person in India who has the problem this document solves. They have never seen this document and do not know its words. They only know their own problem.

First, in "situation", say in one short English line who they are and what they need.

Then write what they would type into a search box, in Hinglish: Hindi in English letters, mixed with everyday English words. People type very few words on a phone, so stay inside the word counts. Write {total} different queries:
{styles}

Rules:
- Write from the person's need, not from the document. Do not copy its phrases. Say official terms the simple way people say them.
- Spoken Hindi only. Never use formal words such as kripya, mahoday, avashyak, prapt or uplabdh.
- Type the way people chat: no full stops, and usually no question mark.
- No names, phone numbers or account numbers.
- Stay on this document's exact topic. Every query must be something this document answers, not the wider subject around it.

Here is the shape of a good answer, for a different document. Do not reuse its words or how its queries begin.
{example}
"""


def _response_model() -> type[BaseModel]:
    fields = {"situation": (str, ...)}
    for style in STYLES:
        size = Field(min_length=style.count, max_length=style.count)
        fields[style.name] = (list[str], size)
    return create_model("QueryBatch", **fields)


QueryBatch = _response_model()

EXAMPLE_QUERIES: tuple[str, ...] = tuple(
    text for example in EXAMPLES for style in STYLES for text in example[style.name]
)


def total_queries() -> int:
    return sum(style.count for style in STYLES)


def _style_lines() -> str:
    return "\n".join(f"- {style.name}: {style.count}, {style.brief}" for style in STYLES)


def example_for(doc: Doc) -> dict[str, str | list[str]]:
    """A stable choice from the pool, so a rerun asks the model the same question."""
    return EXAMPLES[hashlib.sha256(doc.doc_id.encode()).digest()[0] % len(EXAMPLES)]


def build_messages(doc: Doc) -> list[dict[str, str]]:
    """The chat messages for one document."""
    user = USER_PROMPT.format(
        document=doc_to_text(doc)[:MAX_DOC_CHARS],
        total=total_queries(),
        styles=_style_lines(),
        example=json.dumps(example_for(doc), ensure_ascii=False, indent=2),
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def prompt_fingerprint() -> str:
    """A hash of everything that shapes the output, to tie the text to its version."""
    parts = [SYSTEM_PROMPT, USER_PROMPT, _style_lines(), json.dumps(EXAMPLES, sort_keys=True)]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()
