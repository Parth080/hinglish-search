"""Income Tax e-filing portal: citizen-facing FAQs and user manuals, in English and Hindi.

The manuals matter as much as the FAQs. No FAQ says when a refund arrives, but the
refund status manual does, and that is the question this project exists to answer.

What the portal's pages taught this adapter:

* Pages are chosen from an allow list, not by a URL pattern. The sitemap also lists
  placeholders, PDF-only pages, and pages for chartered accountants and statutory
  forms, and their paths do not separate cleanly.
* Hindi lives at ``/hi/<path>``. The sitemap's hreflang alternates are not used,
  because some are wrong: the refund manual's points at an unrelated manual.
* A Hindi page is a translation only if its structure matches the English page. Some
  Hindi pages are older, or were left behind when the English page changed topic, so
  pairing by position is safe only when both pages have the same sections.
* FAQ layouts vary by page, so the question marker is worked out per page.
* The portal has no robots.txt: that address redirects to the home page, which
  ``robots_allows`` reads as allowed. Its policies contain no ban on collection.

Text stays verbatim. Only layout is dropped: question numbers, "Ans." labels, pointers
to other sections, and the navigation, glossary and disclaimer around the content.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal
from urllib.parse import unquote
from xml.etree import ElementTree

from bs4 import BeautifulSoup
from bs4.element import Comment, NavigableString, Tag

from hinglish_search.corpus.fetch import PoliteClient
from hinglish_search.corpus.sources import SourceAdapter
from hinglish_search.schema import Doc, Language, Source
from hinglish_search.text import has_devanagari, normalize

SOURCE_ID = "incometax"
DOMAIN = "tax"
PORTAL = "https://www.incometax.gov.in/iec/foportal/"
SITEMAP_URL = f"{PORTAL}sitemap.xml"
POLICY_URL = f"{PORTAL}using-the-portal/webSitePolicies"
SNAPSHOT_DATE = "2026-11-01"  # when the licence quote below was last read on the portal

LICENSE_QUOTE = (
    "Any material featured on this Portal may be reproduced free of charge, provided such "
    "material is reproduced accurately, in its true context and connotation, and is not used "
    "in any derogatory or misleading manner whatsoever. Wherever such material is being "
    "published or issued to others, the source must be prominently and correctly "
    "acknowledged. However, the permission to reproduce this material shall not extend to any "
    "material which is identified as being the intellectual property of a third party."
)
ATTRIBUTION = (
    "Source: Income Tax Department, Ministry of Finance, Government of India, e-Filing portal. "
    "The Department restricts linking to its portal without prior permission, so this source "
    "is acknowledged by name and its pages are not linked."
)

PageKind = Literal["faq", "manual"]

# Everything else in the sitemap stays out: pages for chartered accountants and other
# intermediaries, statutory forms, placeholders, PDF-only pages, and older copies.
# e-pay-tax-faq repeats 25 questions of help/e-PayTax-faqs with a stale bank list, and
# e-filing-itr2-form-faq repeats help/FileITR-2Online-FAQ for AY 2021-22.
FAQ_PAGES: tuple[str, ...] = (
    # Refunds and bank accounts
    "help/my-bank-account-faq",
    "help/raise-e-filing-service-requests-faq",
    # PAN and Aadhaar
    "help/e-filing-generate-instant-e-pan-faq",
    "help/e-filing-verify-pan-faq",
    "help/e-filing-link-aadhaar-faq",
    # Login and account
    "help/how-to-register-e-filing-faq",
    "help/log-in-e-filing-portal-faq",
    "help/how-to-reset-e-filing-password-faq",
    "help/all-topics/e-filing-services/managing-your-account/change-your-password/faq",
    "help/how-to-generate-e-filing-evc-faq",
    "help/how-to-use-my-e-filing-profile-faq",
    "help/all-topics/e-filing-services/managing-your-user-profile/know-your-ao/faq",
    # Filing a return
    "help/e-filing-itr1-form-sahaj-faq",
    "help/FileITR-2Online-FAQ",
    "help/e-filing-e-verify-your-return-faq",
    "help/e-filing-know-itr-status-faq",
    "help/e-filing-manage-tax-credit-mismatch-faq",
    "help/discard-return/faqs",
    "help/identification-and-generation-of-applicable-itr-individual-faq",
    "help/new-tax-vs-old-tax-regime-faqs",
    "itr-v-faqs",
    "ais-faq",
    "income-tax-calculator-faqs",
    "income-tax-estimator-faqs",
    # Paying tax
    "help/e-PayTax-faqs",
    "help/how-to-create-e-filing-challan-faq",
    "help/make-payment-online-faq",
    "help/make-payment-offline-faq",
    "help/know-payment-status-faq",
    "help/ChallanCorrectionRequest-FAQ",
    # Notices, demands and rectification
    "help/respond-to-e-proceedings-faq",
    "help/respond-to-outstanding-demand-faq",
    "help/perform-rectification-faq",
    "help/view-rectification-status-faq",
    "help/authenticate-notice-faq",
    "help/Compltonotice-faq",
    # Grievances
    "help/how-to-raise-grievances-faq",
)
MANUAL_PAGES: tuple[str, ...] = (
    # Refunds and bank accounts
    "help/refund_status_user_manual",
    "help/my-bank-account",
    "help/how-to-raise-e-filing-service-requests",
    # PAN and Aadhaar
    "help/how-to-generate-instant-e-pan",
    "help/how-to-verify-pan",
    "help/how-to-link-aadhaar",
    # Login and account
    "help/how-to-register-e-filing",
    "help/how-to-log-in-e-filing-portal",
    "help/how-to-reset-e-filing-password",
    "help/how-to-change-e-filing-password",
    "help/how-to-generate-e-filing-evc",
    "help/how-to-use-my-e-filing-profile",
    "help/know-ao",
    # Filing a return
    "help/how-to-file-itr1-form-sahaj",
    "help/how-to-e-verify-your-e-filing-return",
    "help/how-to-know-the-itr-status",
    "help/identification-and-generation-of-applicable-itr-individual",
    # Paying tax
    "help/generate-challan-form",
    "tax-payment-through-netbanking",
    "tax-payment-through-debit-card",
    "tax-payment-over-the-counter",
    "tax-payment-through-neft-rtgs",
    "tax-payment-through-payment-gateway",
    "help/ChallanCorrectionRequest-UserManual",
    "help/Payment%20of%20Demand%20without%20DRN",
    # Notices, demands and rectification
    "help/respond-to-e-proceedings",
    "help/respond-to-outstanding-demand",
    "help/how-to-perform-rectification",
    "help/how-to-view-rectification-status",
    "help/how-to-authenticate-notice",
    # Grievances and legal heirs
    "help/how-to-raise-grievances-UM",
    "help/RegisterasLegalHeirUserManual",
)

MAX_PASSAGE_CHARS = 1500  # a manual section longer than this splits between paragraphs
MAX_HEADING_CHARS = 120
MAX_SUBSECTION_CHARS = 300
MAX_QUESTION_CHARS = 700
MAX_QUESTION_GAP = 2  # tolerates a numbering slip without trusting a list inside an answer
MIN_BOLD_SHARE = 0.8
MAX_PLACEHOLDER_CHARS = 200

_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_BLOCK_TAGS = _HEADING_TAGS | {"article", "blockquote", "center", "dd", "div", "dl", "dt", "hr"}
_BLOCK_TAGS |= {"li", "ol", "p", "pre", "section", "tbody", "td", "th", "thead", "tr", "ul"}
_BOLD_TAGS = frozenset({"b", "strong"})
_SKIPPED_TAGS = frozenset({"iframe", "img", "noscript", "script", "style", "svg"})
_NOT_CONTENT = ".field--name-field-media-document, .sr-only, .visually-hidden"

_PLACEHOLDER = re.compile(r"placeholder page|^\W*(?:placeholder|test|sample)\b", re.IGNORECASE)
# Only the closing disclaimer ends a page. One mid-page disclaimer dates a list of banks.
_TAIL = re.compile(
    r"^(?:\d+\s*[.।:]?\s*)?(?:glossary|related topics|ग्लॉसरी|शब्दावली|संबंधित विषय|सम्बंधित विषय)"
    r"|^(?:disclaimer|अस्वीकरण)\s*:?\s*(?:these faqs|ये अक्सर|$)",
    re.IGNORECASE,
)
_LABELLED_QUESTION = re.compile(
    r"^(?:q(?:ues(?:tion)?)?|प्र(?:श्\u200d?न)?)"  # the word, then a separator or a digit
    r"(?:\s*[.:;\-–—]+\s*|\s*(?=\d))"
    r"(?:(\d{1,3})\s*[.:;)\-–—]*\s*)?"
    r"(.*)$",
    re.IGNORECASE,
)
_NUMBERED_QUESTION = re.compile(r"^(\d{1,3})\s*[.:;)\-–—।]*\s*(\D.*)?$")
_ANSWER_LABEL = re.compile(
    r"^(?:ans(?:wer)?|resolution|response|उत्तर|जवाब|समाधान|प्रतिक्रिया)\s*([.:;\-–—]*)\s*",
    re.IGNORECASE,
)
_SECTION_NUMBER = re.compile(r"^\d+\s*[.:।)]?\s*\D")
_SUBSECTION_NUMBER = re.compile(r"^\d+\.\d+")
_STEP = re.compile(r"^(?:step|चरण)\s*\d", re.IGNORECASE)
_ROW_NUMBER = re.compile(r"^\d{1,3}\.?$")
_SECTION_POINTER = re.compile(
    r"(?:refer\s+to|go\s+to)\s+section\s*\d"
    r"|(?:अनुभाग|धारा|विभाग)\s*[\d.]+\s*(?:\(\w\)\s*)?(?:का संदर्भ लें|देखें|पर जाएँ|चा संदर्भ घ्या)",
    re.IGNORECASE,
)
_ZERO_WIDTH_JOINER = "\u200d"  # Hindi pages put it inside words that the patterns look for
_SENTENCE_END = (".", "।")
_LABEL_END = (":", "：", ":-", "-", "–")


@dataclass(frozen=True)
class PageSpec:
    path: str  # the English path under the portal root, as the sitemap writes it
    kind: PageKind


@dataclass(frozen=True)
class Block:
    """One line of a page body, in reading order. A whole table is one block."""

    text: str
    bold: bool = False
    lead: str = ""  # the bold run at the start of the line
    heading: bool = False
    table: bool = False


@dataclass(frozen=True)
class Passage:
    """One future document, placed by where it sits in the page's own structure."""

    title: str
    text: str
    section: int  # position of its question or headed section on the page
    first_line: int = 0  # where it starts within that section, if the section was split


@dataclass(frozen=True)
class ParsedPage:
    url: str
    lang: Language
    retrieved_on: str
    passages: tuple[Passage, ...]


def page_slug(path: str) -> str:
    """A short stable name for a page, used in document ids and pair keys."""
    parts = unquote(path).strip("/").split("/")
    tail = parts[-2:] if parts[-1].lower() in ("faq", "faqs", "um") else parts[-1:]
    return re.sub(r"[^a-z0-9_]+", "-", "-".join(tail).lower()).strip("-")


def sitemap_paths(xml_text: str) -> set[str]:
    """Portal-relative paths listed in the sitemap."""
    root = ElementTree.fromstring(xml_text)
    locations = (node.text or "" for node in root.iter() if node.tag.endswith("}loc"))
    return {loc.strip()[len(PORTAL) :] for loc in locations if loc.strip().startswith(PORTAL)}


def select_pages(available: Iterable[str]) -> list[PageSpec]:
    """Allowed pages that the sitemap still lists, in allow-list order."""
    listed = set(available)
    faqs = [PageSpec(path, "faq") for path in FAQ_PAGES if path in listed]
    return faqs + [PageSpec(path, "manual") for path in MANUAL_PAGES if path in listed]


def _clean(text: str) -> str:
    return " ".join(text.split())


def _asks(text: str) -> bool:
    return text.rstrip(" .)").endswith("?")


def _row_cells(row: Tag) -> list[str]:
    return [_clean(cell.get_text(" ")) for cell in row.find_all(["td", "th"], recursive=False)]


def _is_bold(tag: Tag) -> bool:
    style = str(tag.get("style") or "").replace(" ", "").lower()
    return tag.name in _BOLD_TAGS or "font-weight:bold" in style or "font-weight:700" in style


def _table_text(table: Tag) -> str:
    """One line per row, cells in order, so a label stays beside its value.

    A cell that only points at another section of the manual is navigation. Its row
    keeps the rest, because the labels often list the options the section describes.
    """
    rows: list[str] = []
    for row in table.find_all("tr"):
        if row.find_parent("table") is table:
            kept = [cell for cell in _row_cells(row) if cell and not _SECTION_POINTER.search(cell)]
            if kept:
                rows.append(" | ".join(kept))
    return "\n".join(rows)


def _holds_questions(table: Tag) -> bool:
    """True for a table used as layout, with a numbered question on its rows."""
    rows = (_row_cells(row) for row in table.find_all("tr"))
    return any(
        len(cells) >= 2 and _ROW_NUMBER.match(cells[0]) and _asks(cells[1]) for cells in rows
    )


class _Flattener:
    """Turns a page body into blocks, keeping which words were bold."""

    def __init__(self) -> None:
        self.blocks: list[Block] = []
        self._runs: list[tuple[str, bool]] = []
        self._in_heading = False

    def flush(self) -> None:
        text = _clean("".join(run for run, _ in self._runs))
        if any(character.isalnum() for character in text):
            total = sum(len(run.strip()) for run, _ in self._runs)
            bold = sum(len(run.strip()) for run, is_bold in self._runs if is_bold)
            self.blocks.append(
                Block(
                    text,
                    bold=bold >= MIN_BOLD_SHARE * total,
                    lead=self._leading_bold(),
                    heading=self._in_heading,
                )
            )
        self._runs = []

    def _leading_bold(self) -> str:
        lead: list[str] = []
        for run, is_bold in self._runs:
            if run.strip() and not is_bold:
                break
            lead.append(run)
        return _clean("".join(lead))

    def walk(self, node: Tag, bold: bool = False) -> None:
        for child in node.children:
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                self._runs.append((str(child), bold))
            elif isinstance(child, Tag) and child.name not in _SKIPPED_TAGS:
                self._visit(child, bold)

    def _visit(self, tag: Tag, bold: bool) -> None:
        if tag.name == "br":
            self.flush()
        elif tag.name == "table" and not _holds_questions(tag):
            self.flush()
            text = _table_text(tag)
            if text:
                self.blocks.append(Block(text, table=True))
        elif tag.name in _BLOCK_TAGS or tag.name == "table":
            self.flush()
            outer = self._in_heading
            self._in_heading = outer or tag.name in _HEADING_TAGS
            self.walk(tag, bold)
            self.flush()
            self._in_heading = outer
        else:
            self.walk(tag, bold or _is_bold(tag))


def page_blocks(soup: BeautifulSoup) -> list[Block]:
    """The content of a page, without navigation, widgets or anything after it."""
    body = soup.select_one(".itd_print_block_data .field--name-body")
    if body is None:
        return []
    for widget in body.select(_NOT_CONTENT):
        widget.decompose()
    flattener = _Flattener()
    flattener.walk(body)
    flattener.flush()
    blocks: list[Block] = []
    for block in flattener.blocks:
        if _TAIL.match(block.text.replace(_ZERO_WIDTH_JOINER, "")):
            break
        blocks.append(block)
    return blocks


def is_placeholder(blocks: Sequence[Block]) -> bool:
    """True for a stub page. PDF-only pages have no blocks at all."""
    text = " ".join(block.text for block in blocks)
    return not text or (len(text) < MAX_PLACEHOLDER_CHARS and bool(_PLACEHOLDER.search(text)))


def page_title(soup: BeautifulSoup) -> str:
    title = soup.title.get_text() if soup.title else ""
    return _clean(title.split("|")[0])


def _question_line(block: Block) -> tuple[str, str]:
    """Split ``<b>3. Question?</b> Answer...`` into the question and the answer's start."""
    if block.lead != block.text and _asks(block.lead):
        return block.lead, block.text[len(block.lead) :].strip()
    return block.text, ""


@dataclass(frozen=True)
class _Start:
    index: int
    number: int | None
    question: str
    labelled: bool = False


def _marked_start(index: int, block: Block) -> _Start | None:
    """A block that carries a question marker, or could."""
    if block.table or len(block.text) > MAX_QUESTION_CHARS:
        return None
    line, _ = _question_line(block)
    label = _LABELLED_QUESTION.match(line)
    if label:
        number = int(label[1]) if label[1] else None
        return _Start(index, number, label[2].strip(), labelled=True)
    numbered = _NUMBERED_QUESTION.match(line)
    if numbered:
        question = (numbered[2] or "").strip()
        if not question or block.bold or _asks(question):
            return _Start(index, int(numbered[1]), question)
    return None


def _question_starts(blocks: Sequence[Block]) -> list[_Start]:
    """Decide which blocks open a question, using the page's own numbering.

    A labelled marker such as ``Q3.`` always counts, because sections may restart the
    numbers. A bare number counts only if it continues the sequence, since numbered
    lists inside answers look just like it. Pages with no numbering at all mark a
    question by a bold line that asks something.
    """
    starts: list[_Start] = []
    expected = 1
    for index, block in enumerate(blocks):
        start = _marked_start(index, block)
        if start is None:
            continue
        if start.labelled or (
            start.number is not None and expected <= start.number <= expected + MAX_QUESTION_GAP
        ):
            starts.append(start)
            expected = start.number + 1 if start.number is not None else expected
    if len(starts) >= 2:
        return starts
    return [
        _Start(index, None, block.text)
        for index, block in enumerate(blocks)
        if block.bold and not block.table and _asks(block.text)
    ]


def _without_answer_label(block: Block) -> str:
    """Drop a leading "Ans." label, a part of the layout and not of the answer."""
    label = _ANSWER_LABEL.match(block.text)
    if label and (label[1] or block.lead == label[0].strip()):
        return block.text[label.end() :]
    return block.text


def _is_section_label(block: Block) -> bool:
    """A short heading between questions. It belongs to no answer."""
    text = block.text
    is_sentence = _asks(text) or text.endswith(_SENTENCE_END)
    is_short = len(text) <= MAX_HEADING_CHARS
    return (block.bold or block.heading) and is_short and not block.table and not is_sentence


def _read_question(start: _Start, body: Sequence[Block]) -> tuple[str, list[str]]:
    """The full question and the lines of its answer.

    A question can run over several bold lines, and pasted PDFs wrap it mid-sentence.
    """
    remaining = list(body)
    question = start.question
    while (
        remaining
        and not remaining[0].table
        and not _is_answer_label(remaining[0])
        and (not question or (remaining[0].bold and not _asks(question)))
    ):
        question = f"{question} {remaining.pop(0).text}".strip()
    while remaining and _is_answer_label(remaining[0]):
        remaining.pop(0)
    while len(remaining) > 1 and _is_section_label(remaining[-1]):
        remaining.pop()
    lines = [_without_answer_label(remaining[0])] if remaining else []
    lines += [block.text for block in remaining[1:]]
    return question, lines


def _is_answer_label(block: Block) -> bool:
    label = _ANSWER_LABEL.match(block.text)
    return bool(label) and label.end() == len(block.text)


def parse_faq(blocks: Sequence[Block]) -> list[Passage]:
    """One passage per question. An answer runs to the next question."""
    starts = _question_starts(blocks)
    passages: list[Passage] = []
    for position, start in enumerate(starts):
        end = starts[position + 1].index if position + 1 < len(starts) else len(blocks)
        _, same_line = _question_line(blocks[start.index])
        body = list(blocks[start.index + 1 : end])
        if same_line:
            body.insert(0, Block(same_line))
        question, lines = _read_question(start, body)
        text = "\n".join(line for line in lines if line)
        if question and text:
            passages.append(Passage(question, text, position))
    return passages


def _is_numbered_heading(block: Block) -> bool:
    """A numbered line that starts in bold or sits in a heading tag.

    The numbers are what the two languages share. Bold and heading tags alone differ
    between an English page and its Hindi copy. "3.1" can end like a sentence or run
    long, but a plain "1." may just be a numbered list item.
    """
    text = block.text
    if block.table or _STEP.match(text) or not (block.heading or block.lead):
        return False
    if _SUBSECTION_NUMBER.match(text):
        return len(text) <= MAX_SUBSECTION_CHARS
    if not _SECTION_NUMBER.match(text) or len(text) > MAX_HEADING_CHARS:
        return False
    return block.heading or not text.endswith(_SENTENCE_END)


def _section_starts(blocks: Sequence[Block]) -> set[int]:
    """Blocks that open a section. A few manuals have no numbers, only heading tags."""
    numbered = {index for index, block in enumerate(blocks) if _is_numbered_heading(block)}
    if numbered:
        return numbered
    return {
        index
        for index, block in enumerate(blocks)
        if block.heading and len(block.text) <= MAX_HEADING_CHARS
    }


def _is_label(block: Block) -> bool:
    """A line that introduces what follows, and must stay attached to it."""
    return block.text.endswith(_LABEL_END) or (block.bold and len(block.text) <= 80)


def _split_section(blocks: Sequence[Block]) -> list[list[Block]]:
    """Split a long section between paragraphs. Tables and labels are never cut off."""
    parts: list[list[Block]] = []
    current: list[Block] = []
    size = 0
    for block in blocks:
        if current and size + len(block.text) > MAX_PASSAGE_CHARS and not _is_label(current[-1]):
            parts.append(current)
            current, size = [], 0
        current.append(block)
        size += len(block.text)
    if current:
        parts.append(current)
    return parts


def parse_manual(blocks: Sequence[Block], title: str) -> list[Passage]:
    """One passage per headed section, opening with its heading.

    The heading stays in the text, not the title. Most manuals share headings such as
    "Prerequisites for availing this service", and in a title that shared wording
    would make the corpus build link unrelated manuals across the split.
    """
    starts = _section_starts(blocks)
    sections: list[tuple[str, list[Block]]] = []
    for index, block in enumerate(blocks):
        if index in starts:
            sections.append((block.text, []))
        elif sections:
            sections[-1][1].append(block)
        elif not block.heading and normalize(block.text) != normalize(title):
            sections.append(("", [block]))

    passages: list[Passage] = []
    for number, (heading, body) in enumerate(sections):
        first_line = 0
        for part in _split_section(body):
            lines = [heading] if heading else []
            lines += [block.text for block in part]
            passages.append(Passage(title, "\n".join(lines), number, first_line))
            first_line += len(part)
    return passages


def parse_page(html: str, kind: PageKind) -> list[Passage]:
    soup = BeautifulSoup(html, "lxml")
    blocks = page_blocks(soup)
    if is_placeholder(blocks):
        return []
    return parse_faq(blocks) if kind == "faq" else parse_manual(blocks, page_title(soup))


def _read_page(client: PoliteClient, spec: PageSpec, lang: Language) -> ParsedPage | None:
    """Fetch and parse one language of a page. None if there is nothing usable."""
    url = f"{PORTAL}{spec.path}" if lang == "en" else f"{PORTAL}hi/{spec.path}"
    if not client.robots_allows(url):
        return None
    page = client.get(url)
    if page.status != 200:
        return None
    passages = parse_page(page.text, spec.kind)
    if lang == "hi" and not any(has_devanagari(item.text) for item in passages):
        return None  # includes an English stub served at the Hindi address
    return ParsedPage(url, lang, page.fetched_at[:10], tuple(passages)) if passages else None


def _by_section(passages: Sequence[Passage]) -> dict[int, list[int]]:
    sections: dict[int, list[int]] = {}
    for index, passage in enumerate(passages):
        sections.setdefault(passage.section, []).append(index)
    return sections


def pair_positions(english: Sequence[Passage], hindi: Sequence[Passage]) -> list[tuple[int, int]]:
    """Passages that translate each other, as (English index, Hindi index).

    Position is trusted only when both pages have the same sections, because a Hindi
    page can be an older version of the English one. A long manual section splits by
    size, which differs by language, so a section pairs only if its parts begin on the
    same lines. Otherwise a part would pair with a neighbour that only partly overlaps.
    """
    english_sections, hindi_sections = _by_section(english), _by_section(hindi)
    if list(english_sections) != list(hindi_sections):
        return []
    pairs: list[tuple[int, int]] = []
    for section, english_parts in english_sections.items():
        hindi_parts = hindi_sections[section]
        english_starts = [english[index].first_line for index in english_parts]
        if english_starts == [hindi[index].first_line for index in hindi_parts]:
            pairs.extend(zip(english_parts, hindi_parts))
    return pairs


def _page_docs(slug: str, versions: Sequence[ParsedPage]) -> Iterator[Doc]:
    """Documents of one page, in every language it has.

    The build keeps a page on one side of the split by its url, and joins a page to its
    translation through pair keys. A Hindi page with no pairs has neither link, so it
    could be held out while its English twin trains the model. Sharing the English url
    closes that gap. Its own address stays derivable: the portal path under ``hi/``.
    """
    by_lang = {version.lang: version for version in versions}
    keys: dict[tuple[Language, int], str] = {}
    if len(by_lang) == 2:
        for english, hindi in pair_positions(by_lang["en"].passages, by_lang["hi"].passages):
            keys["en", english] = keys["hi", hindi] = f"incometax:{slug}:{english}"
    shares_url = len(by_lang) == 2 and not keys
    for version in versions:
        for index, passage in enumerate(version.passages):
            yield Doc(
                doc_id=f"incometax:{version.lang}:{slug}:{index}",
                source_id=SOURCE_ID,
                domain=DOMAIN,
                lang=version.lang,
                title=passage.title,
                text=passage.text,
                url=by_lang["en"].url if shares_url else version.url,
                pair_key=keys.get((version.lang, index)),
                retrieved_on=version.retrieved_on,
            )


class IncomeTaxAdapter(SourceAdapter):
    source = Source(
        source_id=SOURCE_ID,
        name="Income Tax e-Filing portal FAQs and user manuals",
        publisher="Income Tax Department, Ministry of Finance, Government of India",
        domain=DOMAIN,
        url=PORTAL,
        languages=["en", "hi"],
        license_class="reproduce-with-attribution",
        license_url=POLICY_URL,
        license_quote=LICENSE_QUOTE,
        attribution=ATTRIBUTION,
        retrieved_on=SNAPSHOT_DATE,
    )

    def collect(self, client: PoliteClient) -> Iterator[Doc]:
        listed = sitemap_paths(client.get(SITEMAP_URL).text)
        for spec in select_pages(listed):
            versions = [_read_page(client, spec, lang) for lang in ("en", "hi")]
            yield from _page_docs(page_slug(spec.path), [page for page in versions if page])


ADAPTER = IncomeTaxAdapter()
