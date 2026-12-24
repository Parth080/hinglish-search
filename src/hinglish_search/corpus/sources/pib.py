"""Press Information Bureau: FAQ documents and factsheets that PIB wrote itself.

PIB's grant is real, but it "shall not extend to any third-party material" and sends
readers to "the departments/copyright holders concerned", so ministry content stays
out even on PIB's own site. Two checks decide what enters, and ``review_pages``
records the outcome and the reason for every listed page:

* Licence. An FAQ document counts only if the English FAQ list files it under "PIB
  Backgrounder". A factsheet counts only if it is signed "PIB Research": the
  factsheet list has no headings and its ministry filter changes nothing, so the
  signature is the only mark of authorship there. Press releases are never read.
* Citizen need. Most PIB Research pages report on policy, statistics, projects and
  events. ``CITIZEN_PAGES`` is the reviewed allow list: a page stays only if a person
  could use it to get, use or claim something for themselves, and a page nobody has
  reviewed stays out.

Hindi pages never qualify alone. The Hindi FAQ list files everything under "अन्य"
(Others), so a Hindi page enters only as the twin of an allowed English page: the
English page must link to it, and it must not name a different English page. That
second check matters, because some factsheets also list another factsheet's Hindi
page.

Inside a pair, documents join by position only when both pages split into the same
number of parts. Otherwise they stay unpaired, because pairing by position on
unequal pages was right only half the time. Those Hindi documents take the English
page's url, because a pair key or a shared url is the only thing that keeps two pages
on one side of the split. On the real build two such pages crossed it, which left
Hindi documents held out while their English twins trained the model.

Text stays verbatim. Only layout is dropped: question numbers, "Q:" and "A:" labels,
and the references, PDF links and sign-off that follow the body.

``robots.txt`` is a placeholder HTML page, which counts as allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Literal
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
from bs4.element import Comment, NavigableString, PageElement, Tag

from hinglish_search.corpus.fetch import FetchError, Page, PoliteClient
from hinglish_search.corpus.sources import SourceAdapter
from hinglish_search.corpus.sources._html import block_lines
from hinglish_search.schema import Doc, Language, Source
from hinglish_search.text import has_devanagari

Kind = Literal["faq", "factsheet"]

SITE = "https://www.pib.gov.in"
LIST_URLS: dict[Kind, str] = {
    "faq": f"{SITE}/Viewfaq.aspx?MenuId=709&reg=3&lang=1",
    "factsheet": f"{SITE}/AllFactsheet.aspx?MenuId=12&reg=3&lang=1",
}
DETAIL_URLS: dict[Kind, str] = {
    "faq": f"{SITE}/FaqDetails.aspx?NoteId={{page_id}}&ModuleId=4",
    "factsheet": f"{SITE}/FactsheetDetails.aspx?Id={{page_id}}",
}
_DETAIL_PAGE_NAMES: dict[Kind, str] = {"faq": "FaqDetails", "factsheet": "FactsheetDetails"}

PIB_FAQ_HEADING = "PIB Backgrounder"
HINDI_LABEL = "हिन्दी"
ENGLISH_LABEL = "English"

SNAPSHOT_DATE = "2026-11-01"
LICENSE_QUOTE = (
    "Material featured on this website may be reproduced free of charge and there is no need "
    "for any prior approval for using the content. The permission to reproduce this material "
    "shall not extend to any third-party material. Authorisation to reproduce such material "
    "must be obtained from the departments/copyright holders concerned. The material must be "
    "reproduced accurately and not used in a derogatory manner or in a misleading context. "
    "Wherever the material is being published or issued to others, the source must be "
    "prominently acknowledged."
)

# The citizen rule. Every entry was read, and says what a person can do with the page.
# Everything else stays out: national statistics, infrastructure projects, laws for one
# sector, programmes for businesses or institutions, events, awards, policy debate and
# progress reports, including ones that name schemes only to count their beneficiaries.
# Factsheet 150699 (ethanol) also stays out, because it quotes company executives, which
# is third-party material; FAQ 159183 answers the same questions in PIB's own words.
CITIZEN_PAGES: dict[Kind, dict[str, str]] = {
    "faq": {
        "158727": "Street vendors apply for these loans.",
        "158511": "Rural households claim work, wages and allowances under this Act.",
        "159183": "Petrol vehicle owners ask how E20 affects mileage, older engines and price.",
        "155252": "People ask what the new GST rates change on what they buy, insure and sell.",
        "154252": "Villages get broadband, Wi-Fi hotspots and home fibre through this network.",
    },
    "factsheet": {
        "151136": "Rural households claim work and wages under this Act.",
        "151099": "SC and ST entrepreneurs register here and claim subsidies and reimbursements.",
        "151062": "Electric vehicle buyers claim this purchase incentive.",
        "151039": "Phone owners verify an IMEI and block a lost handset.",
        "151009": "Households weigh a piped gas connection against cylinders.",
        "150962": "People pay with UPI every day and ask about its features and limits.",
        "150905": "Women and girls claim these maternity, savings and education benefits.",
        "150834": "Patients use Ayushman Bharat, Jan Aushadhi and telemedicine services.",
        "150832": "People open Jan Dhan accounts and join insurance, pension and loan schemes.",
        "150733": "Students get their degrees and marksheets from this depository.",
        "150719": "Artisans sell on this marketplace and buyers order from it.",
        "150695": "Young people register on MY Bharat for programmes and volunteering.",
        "150693": "Students store credits and get an APAAR ID here.",
        "150678": "Women call this helpline for support and to register complaints.",
        "150669": "People call the MANAS helpline to report drugs or seek help.",
        "150656": "Self-help groups sell on eSARAS and buyers order from it.",
        "150641": "Farmers call or message Kisan Sarathi for advice.",
        "150639": "Students and teachers learn on DIKSHA.",
    },
}

_ASPNET = "ctl00$ContentPlaceHolder1$"
YEAR_FIELD = f"{_ASPNET}ddlYear"
# The filters a browser posts when a reader picks a year. Zero means "All".
_YEAR_POSTBACK = {
    "__EVENTTARGET": YEAR_FIELD,
    "__EVENTARGUMENT": "",
    f"{_ASPNET}ddlMinistry": "0",
    f"{_ASPNET}ddlSector": "0",
    f"{_ASPNET}ddlday": "0",
    f"{_ASPNET}ddlMonth": "0",
}
_VIEW_STATE_FIELDS = (
    "__VIEWSTATE",
    "__VIEWSTATEGENERATOR",
    "__VIEWSTATEENCRYPTED",
    "__EVENTVALIDATION",
)

_RELEASE_ID = "ContentPlaceHolder1_ReleaseId"
_PAGE_ID = re.compile(r"(?:NoteId|Id)=(\d+)")

_BLOCK_TAGS = frozenset(
    {"div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ol", "p", "table", "td", "th", "tr", "ul"}
)
_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_BOLD_TAGS = frozenset({"b", "strong"})
_UNREAD_TAGS = frozenset({"iframe", "script", "style"})
_WHITE_TEXT = re.compile(r"(?<!-)color:\s*(?:white|#f{3,6}\b)", re.IGNORECASE)  # banners

BOLD_SHARE = 0.75  # a line counts as bold if this share of its letters is bold
MAX_HEADING_CHARS = 120

_END_OF_BODY = re.compile(
    r"""
    (?:references?|sources?|संदर्भ|सन्दर्भ)\s*:?
    | (?:please\s+)?(?:click|see|kindly\s+find).{0,30}pdf.*
    | .{0,30}(?:pdf|पीडीएफ).{0,30}(?:देख|क्लिक).*
    | [*\-\s]{3,}
    | pib\s+research | pib\s*रिसर्च | पीआईबी\s*(?:रिसर्च|शोध)
    """,
    re.IGNORECASE | re.VERBOSE,
)
_SIGNATURE = re.compile(r"pib\s+research", re.IGNORECASE)
_QUESTION_LABEL = re.compile(
    r"^(?:(?:q|प्रश्न)(?:\s*\.?\s*\d+\s*[.:)]?|\s*[.:)])|\d{1,3}\s*[.)])\s*", re.IGNORECASE
)
_ANSWER_LABEL = re.compile(r"^(?:a|ans|answer|उत्तर)\s*:\s*", re.IGNORECASE)
_LIST_MARK = re.compile(r"[•●▪◦–—-]|\(?\w{1,2}[).]\s")


@dataclass(frozen=True)
class ListedPage:
    """One page as a list shows it. Only FAQ lists have a heading to be listed under."""

    kind: Kind
    page_id: str
    title: str
    listed_under: str = ""


@dataclass(frozen=True)
class Line:
    text: str
    bold: bool = False
    in_list: bool = False


@dataclass(frozen=True)
class Section:
    """One future document: a question and its answer, or a heading and its passage."""

    heading: str
    text: str


@dataclass(frozen=True)
class Detail:
    """A parsed detail page. ``links`` holds (language label, page id) pairs."""

    page_id: str
    url: str
    title: str
    lines: tuple[Line, ...]
    signed: bool
    links: tuple[tuple[str, str], ...]
    retrieved_on: str


@dataclass(frozen=True)
class Review:
    """What happened to one listed page, and why."""

    page: ListedPage
    allowed: bool
    reason: str
    english: Detail | None = None
    hindi: Detail | None = None


def parse_listing(html: str, kind: Kind) -> list[ListedPage]:
    """Every page on a list, with the heading it sits under on FAQ lists."""
    soup = BeautifulSoup(html, "lxml")
    pages: list[ListedPage] = []
    for link in soup.select(f"a[href*='{_DETAIL_PAGE_NAMES[kind]}']"):
        heading = link.find_previous("h3") if kind == "faq" else None
        pages.append(
            ListedPage(
                kind=kind,
                page_id=_PAGE_ID.search(link["href"])[1],
                title=" ".join(link.get_text().split()),
                listed_under=" ".join(heading.get_text().split()) if heading else "",
            )
        )
    return pages


def reject_listed(page: ListedPage) -> str | None:
    """Why a page is out before reading it, or None if it may go on.

    An FAQ list heading is the licence evidence, so anything but the PIB heading is out.
    """
    if page.kind == "faq" and page.listed_under != PIB_FAQ_HEADING:
        return f"listed under {page.listed_under or 'no heading'}, not {PIB_FAQ_HEADING}"
    if page.page_id not in CITIZEN_PAGES[page.kind]:
        return "not on the reviewed list of citizen pages"
    return None


def reject_signature(page: ListedPage, detail: Detail) -> str | None:
    """Why a factsheet is out after reading it, or None if it is signed by PIB."""
    if page.kind == "factsheet" and not detail.signed:
        return "not signed PIB Research"
    return None


def licence_basis(page: ListedPage) -> str:
    if page.kind == "faq":
        return f"Listed under {PIB_FAQ_HEADING}."
    return "Signed PIB Research."


def _read_lines(nodes: Iterable[PageElement]) -> list[Line]:
    """Turn page nodes into lines, one per block and per ``<br>``, noting bold text.

    Text is joined without separators, because tags can split a word ("NREG<b>A</b>").
    A table with one cell is a layout box, so its contents read as ordinary lines. A
    real table becomes one line per row, so a value stays beside its neighbours.
    """
    lines: list[Line] = []
    pieces: list[tuple[str, bool]] = []

    def end_line(in_list: bool) -> None:
        text = " ".join("".join(piece for piece, _ in pieces).split())
        if text:
            letters = len(text.replace(" ", ""))
            bold = sum(len("".join(piece.split())) for piece, is_bold in pieces if is_bold)
            lines.append(Line(text, bold >= BOLD_SHARE * letters, in_list))
        pieces.clear()

    def visit(node: PageElement, bold: bool, in_list: bool) -> None:
        if isinstance(node, Comment):
            return
        if isinstance(node, NavigableString):
            pieces.append((str(node), bold))
        elif not isinstance(node, Tag) or node.name in _UNREAD_TAGS:
            return
        elif node.name == "br":
            end_line(in_list)
        elif node.name == "table" and len(node.find_all(["td", "th"])) > 1:
            end_line(in_list)
            lines.extend(_table_lines(node))
        elif node.name in _BLOCK_TAGS:
            end_line(in_list)
            inner_list = in_list or node.name == "li"
            inner_bold = bold or node.name in _HEADING_TAGS
            for child in node.children:
                visit(child, inner_bold, inner_list)
            end_line(inner_list)
        else:
            inner_bold = bold or node.name in _BOLD_TAGS
            inner_bold = inner_bold or bool(_WHITE_TEXT.search(node.get("style", "")))
            for child in node.children:
                visit(child, inner_bold, in_list)

    for node in nodes:
        visit(node, False, False)
    end_line(False)
    return lines


def _table_lines(table: Tag) -> list[Line]:
    rows: list[Line] = []
    for row in table.find_all("tr"):
        cells = [" ".join(block_lines(cell)) for cell in row.find_all(["td", "th"])]
        text = " | ".join(cell for cell in cells if cell)
        if text:
            rows.append(Line(text))
    return rows


def _body_start(soup: BeautifulSoup, kind: Kind) -> tuple[str, Tag]:
    """The page title, and the block just before the body."""
    if kind == "faq":
        return (
            " ".join(soup.select_one("h2.faq-heading").get_text().split()),
            soup.select_one("div.ReleaseDateSubHead"),
        )
    heading = soup.select_one("h2.pageHead")
    return " ".join(heading.get_text().split()), heading.find_next_sibling("div")


def _body_nodes(start: Tag) -> Iterator[PageElement]:
    """The siblings after ``start``, up to the one holding PIB's release id."""
    for node in start.next_siblings:
        if isinstance(node, Tag) and (node.get("id") == _RELEASE_ID or node.find(id=_RELEASE_ID)):
            return
        yield node


def _language_links(soup: BeautifulSoup) -> tuple[tuple[str, str], ...]:
    return tuple(
        (" ".join(link.get_text().split()), _PAGE_ID.search(link["href"])[1])
        for link in soup.select("div.ReleaseLang a")
    )


def parse_detail(page: Page, kind: Kind, page_id: str) -> Detail:
    soup = BeautifulSoup(page.text, "lxml")
    title, start = _body_start(soup, kind)
    lines = _read_lines(_body_nodes(start))
    return Detail(
        page_id=page_id,
        url=DETAIL_URLS[kind].format(page_id=page_id),
        title=title,
        lines=tuple(_until_end_of_body(lines)),
        signed=any(_SIGNATURE.fullmatch(line.text) for line in lines),
        links=_language_links(soup),
        retrieved_on=page.fetched_at[:10],
    )


def _until_end_of_body(lines: Sequence[Line]) -> list[Line]:
    """Cut references, PDF links and the sign-off, which all follow the body."""
    for position, line in enumerate(lines):
        if _END_OF_BODY.fullmatch(line.text):
            return list(lines[:position])
    return list(lines)


def _is_heading(line: Line) -> bool:
    return (
        line.bold
        and not line.in_list
        and len(line.text) <= MAX_HEADING_CHARS
        and not line.text.endswith((".", "।", ",", ";"))
        and not _LIST_MARK.match(line.text)
    )


def _is_question(line: Line) -> bool:
    return line.bold and line.text.endswith(("?", "？"))


def split_questions(lines: Sequence[Line]) -> list[Section]:
    """One section per question. Text before the first question is an introduction.

    A question with no answer is a section title, such as "Was the Ethanol Policy
    Rushed?". A heading left at the end of an answer titles the questions after it.
    """
    sections: list[Section] = []
    question = ""
    answer: list[Line] = []

    def close_question() -> None:
        while answer and _is_heading(answer[-1]):
            answer.pop()
        if question and answer:
            sections.append(Section(question, "\n".join(line.text for line in answer)))

    for line in lines:
        if _is_question(line):
            close_question()
            question, answer = _QUESTION_LABEL.sub("", line.text), []
            continue
        text = line.text if answer else _ANSWER_LABEL.sub("", line.text)
        if text:
            answer.append(replace(line, text=text))
    close_question()
    return sections


def split_passages(lines: Sequence[Line]) -> list[Section]:
    """One section per heading. A heading with nothing under it adds no section.

    A lone unfinished line before the first heading is a tagline, not a passage.
    """
    sections: list[Section] = []
    heading = ""
    body: list[str] = []

    def close_passage() -> None:
        tagline = not heading and len(body) == 1 and not body[0].endswith((".", "।"))
        if body and not tagline:
            sections.append(Section(heading, "\n".join(body)))

    for line in lines:
        if _is_heading(line):
            close_passage()
            heading, body = line.text, []
        else:
            body.append(line.text)
    close_passage()
    return sections


def split_sections(detail: Detail, kind: Kind) -> list[Section]:
    return split_questions(detail.lines) if kind == "faq" else split_passages(detail.lines)


def _fetch(client: PoliteClient, url: str) -> Page:
    page = client.get(url)
    if page.status != 200:
        raise FetchError(f"{url}: HTTP {page.status}")
    return page


def _post_year(client: PoliteClient, url: str, form: dict[str, str], year: str) -> Page:
    """Ask a list for one year, as its dropdown does, with ``get``'s pacing and cache.

    Year filters are ASP.NET postbacks and ``PoliteClient`` has no POST yet. Until it
    does, this borrows the parts that keep the client polite. The cache key is the
    list url with a fragment, which is never sent to the server.
    """
    cache_key = f"{url}#year={year}"
    body_path, meta_path = client._paths(cache_key)
    if body_path.exists() and meta_path.exists():
        return client.get(cache_key)
    client._wait_for_turn(urlsplit(url).netloc)
    response = client._http.post(url, data=form | {YEAR_FIELD: year})
    if response.status_code != 200:
        raise FetchError(f"{cache_key}: HTTP {response.status_code}")
    return client._store(cache_key, response, body_path, meta_path)


def list_pages(client: PoliteClient, kind: Kind) -> list[ListedPage]:
    """Every page of one list, across all the years its dropdown offers."""
    url = LIST_URLS[kind]
    first = _fetch(client, url)
    soup = BeautifulSoup(first.text, "lxml")
    form = dict(_YEAR_POSTBACK)
    for name in _VIEW_STATE_FIELDS:
        form[name] = soup.find("input", attrs={"name": name})["value"]

    options = soup.find("select", attrs={"name": YEAR_FIELD}).find_all("option")
    pages = parse_listing(first.text, kind)
    for option in options:
        if not option.has_attr("selected"):
            pages.extend(parse_listing(_post_year(client, url, form, option["value"]).text, kind))
    return pages


def _read_detail(client: PoliteClient, kind: Kind, page_id: str) -> Detail:
    page = _fetch(client, DETAIL_URLS[kind].format(page_id=page_id))
    return parse_detail(page, kind, page_id)


def _hindi_twin(client: PoliteClient, kind: Kind, english: Detail) -> Detail | None:
    """The Hindi page the English page links to and that does not belong elsewhere.

    A page linking back wins. A few Hindi pages list no languages at all, so a page
    with no English link still counts. A link to another English page rules it out.
    """
    candidates = [
        candidate
        for label, page_id in english.links
        if label == HINDI_LABEL
        and has_devanagari((candidate := _read_detail(client, kind, page_id)).title)
    ]
    for candidate in candidates:
        if (ENGLISH_LABEL, english.page_id) in candidate.links:
            return candidate
    for candidate in candidates:
        if not any(label == ENGLISH_LABEL for label, _ in candidate.links):
            return candidate
    return None


def review_page(client: PoliteClient, page: ListedPage) -> Review:
    rejected = reject_listed(page)
    if rejected:
        return Review(page, False, rejected)
    english = _read_detail(client, page.kind, page.page_id)
    rejected = reject_signature(page, english)
    if rejected:
        return Review(page, False, rejected)
    reason = f"{licence_basis(page)} {CITIZEN_PAGES[page.kind][page.page_id]}"
    return Review(page, True, reason, english, _hindi_twin(client, page.kind, english))


def review_pages(client: PoliteClient) -> list[Review]:
    """Decide every listed page, keeping the reason for each one.

    A reviewed page missing from the lists is an error. The corpus would otherwise
    shrink without anyone noticing.
    """
    listed = list_pages(client, "faq") + list_pages(client, "factsheet")
    found = {(page.kind, page.page_id) for page in listed}
    missing = sorted(
        (kind, page_id)
        for kind, pages in CITIZEN_PAGES.items()
        for page_id in pages
        if (kind, page_id) not in found
    )
    if missing:
        raise ValueError(f"reviewed pages are gone from PIB's lists: {missing}")
    return [review_page(client, page) for page in listed]


def _doc_title(detail: Detail, section: Section) -> str:
    """Page title and heading, so a question like "How are wages paid?" stands alone."""
    if not section.heading:
        return detail.title
    if section.heading.startswith(detail.title):
        return section.heading
    return f"{detail.title}: {section.heading}"


def build_docs(kind: Kind, english: Detail, hindi: Detail | None) -> Iterator[Doc]:
    """Documents for one English page and its Hindi twin, paired where it is safe."""
    english_sections = split_sections(english, kind)
    hindi_sections = split_sections(hindi, kind) if hindi else []
    if not english_sections:
        raise ValueError(f"{english.url}: no sections found; the page layout may have changed")
    paired = len(english_sections) == len(hindi_sections)
    shares_url = bool(hindi_sections) and not paired

    sides: list[tuple[Language, Detail | None, list[Section]]] = [
        ("en", english, english_sections),
        ("hi", hindi, hindi_sections),
    ]
    for lang, detail, sections in sides:
        for position, section in enumerate(sections, start=1):
            yield Doc(
                doc_id=f"pib-{kind}-{detail.page_id}-{position:02d}",
                source_id="pib",
                domain="schemes",
                lang=lang,
                title=_doc_title(detail, section),
                text=section.text,
                url=english.url if shares_url else detail.url,
                pair_key=f"pib-{kind}-{english.page_id}-{position:02d}" if paired else None,
                retrieved_on=detail.retrieved_on,
            )


class PibAdapter(SourceAdapter):
    source = Source(
        source_id="pib",
        name="PIB Research Unit FAQs and factsheets",
        publisher="Press Information Bureau, Government of India",
        domain="schemes",
        url=LIST_URLS["faq"],
        languages=["en", "hi"],
        license_class="reproduce-with-attribution",
        license_url="https://pib.gov.in/Content/102_2_Copyright-Policy.aspx",
        license_quote=LICENSE_QUOTE,
        attribution="Source: Press Information Bureau, Government of India (pib.gov.in)",
        retrieved_on=SNAPSHOT_DATE,
    )

    def collect(self, client: PoliteClient) -> Iterable[Doc]:
        if not client.robots_allows(LIST_URLS["faq"]):
            raise PermissionError(f"robots.txt forbids {LIST_URLS['faq']}")
        for review in review_pages(client):
            if review.allowed:
                yield from build_docs(review.page.kind, review.english, review.hindi)


ADAPTER = PibAdapter()
