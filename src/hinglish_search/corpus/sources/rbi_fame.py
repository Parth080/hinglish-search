"""RBI Financial Awareness Messages (FAME), Fourth Edition: one document per message.

The grant covers this booklet only, not rbi.org.in, and RBI restricts deep links, so
the attribution names the booklet by title and edition. Each message has its own
url fragment, so messages can fall on either side of the split. ``robots.txt`` is
unreadable (418 on www and the bare domain), which counts as allowed. The Hindi
edition is not used: its text layer is garbled, so it would need OCR.

The booklet is a designed layout, so its text layer needs real work:

* Frames are drawn in no reading order, and a label such as "Dos" comes after its
  own list. Read in drawing order, "Never share your PIN" lands under "Dos". Frames
  are put back in order by position.
* Table rules are drawn, not text, so each table's grid is pinned by hand.
* Some glyphs are misreported. The rupee font draws a backtick as a rupee sign, and
  the dingbat fonts draw letters as bullets.
* Printed formulas are stacked fragments with no linear reading, so they are left
  out, like the artwork. The sentences around them still make sense.

All of this is safe to pin because the url serves one fixed edition, which
``messages_from_runs`` checks before reading anything else.
"""

from __future__ import annotations

import io
import re
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

from pypdf import PageObject, PdfReader

from hinglish_search.corpus.fetch import FetchError, PoliteClient
from hinglish_search.corpus.sources import SourceAdapter
from hinglish_search.schema import Doc, Source

PDF_URL = "https://www.rbi.org.in/commonman/images/FAME202426022024.pdf"
GRANT = "Reproduction is permitted provided the source is acknowledged"
EDITION = "Fourth Edition - February 2024"

# Page numbers are the PDF's own, as a viewer shows them.
_GRANT_PAGE = 2
_CONTENTS_PAGE = 5
_PRINTED_PAGE_OFFSET = 6  # printed page 1 is PDF page 7

_BODY_TOP = 575.0  # above this: the running header
_BODY_BOTTOM = 30.0  # below this: the page number
_HEADING_TOP = 520.0  # a message heading sits above this, in 14 point or larger
_HEADING_SIZE = 14.0
_BASELINE_TOLERANCE = 3.0  # a heading's tag and title sit a little apart
_MAX_LINE_GAP = 2.0  # in font sizes; a bigger drop starts a new frame
_SAME_ROW_BAND = 6.0  # frames whose tops are this close sit side by side

_BULLET = "•"
_RUPEE_FONT = "RupeeForadian"
_BULLET_FONTS = ("Wingdings-Regular", "Webdings")
_UNPRINTED_FONT = "Courier"  # stray text inside artwork; it never appears on the page
_BOLD_WEIGHTS = ("Bold", "Black", "Medium")

_CONTENTS_ENTRY = re.compile(r"Message (\d+) -\s*(.+?)\s*\.{3,}\s*(\d+)")
_OPEN_ENDED = re.compile(r"(?:[-/]|(?:https?://|www\.)\S*)$")  # the next line continues the word

# Bands of a page, as (bottom, top), left out. Pages 18 and 19 hold formula fragments
# and page 22 a label on a banknote. The labels on page 9 need their ticks and crosses:
# without them, "For personal expenditure" reads as an example of good borrowing.
_ARTWORK_BANDS = {
    9: (365.0, 460.0),
    18: (250.0, 332.0),
    19: (95.0, 125.0),
    22: (350.0, 360.0),
}

# Where the text layer differs from the printed page, fixed literally because the
# edition is fixed. Some gaps are position jumps that lose a space or invent one, and
# one heading is followed by a white spacer repeating its first words.
_PRINTED_AS = {
    "money has a‘Time": "money has a ‘Time",
    "rbi.org.into report": "rbi.org.in to report",
    "infor Mation": "inforMation",
    "( www.udgam": "(www.udgam",
    "Ombudsman? When to approach": "Ombudsman?",
}


@dataclass(frozen=True)
class Run:
    """A stretch of text drawn in one font, at a position on the page."""

    x: float
    y: float
    font: str
    size: float
    text: str


@dataclass(frozen=True)
class Message:
    number: int
    title: str
    text: str


@dataclass(frozen=True)
class _Table:
    """A printed table: edges of its rows, top down, and of its columns, left to right.

    The first row is the header. Every cell is kept beside its column's name.
    """

    rows: tuple[float, ...]
    bottom: float
    columns: tuple[float, ...]

    def holds(self, run: Run) -> bool:
        return self.bottom < run.y < self.rows[0]

    def cell(self, run: Run) -> tuple[int, int]:
        row = sum(top > run.y for top in self.rows) - 1
        return row, bisect_right(self.columns, run.x) - 1


_TABLES = {
    21: _Table(rows=(250.0, 238.0), bottom=105.0, columns=(30.0, 195.0)),
    28: _Table(
        rows=(398.0, 372.0, 295.0, 204.0, 136.0),
        bottom=85.0,
        columns=(30.0, 150.0, 225.0, 295.0),
    ),
    35: _Table(rows=(430.0, 410.0, 388.0, 280.0), bottom=240.0, columns=(30.0, 260.0)),
}

_Line = list[Run]


def read_runs(page: PageObject) -> list[Run]:
    """The page's printed text in drawing order, without running headers."""
    runs: list[Run] = []

    def drop_tightening_kerns(operator, operands, _cm, _tm) -> None:
        # pypdf reads any large kern as a space, turning "Taking" into "T aking". A
        # positive kern pulls letters together, so it can never be a gap.
        if operator == b"TJ":
            operands[0][:] = [
                part for part in operands[0] if not (isinstance(part, (int, float)) and part > 0)
            ]

    def keep_run(text, cm, tm, font, size) -> None:
        y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
        name = str(font.get("/BaseFont", "")).lstrip("/").split("+")[-1] if font else ""
        if not text.strip() or name == _UNPRINTED_FONT or not _BODY_BOTTOM < y < _BODY_TOP:
            return
        if name in _BULLET_FONTS:
            text = f"{_BULLET} "
        elif name == _RUPEE_FONT:
            text = text.replace("`", "₹")
        x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
        runs.append(Run(round(x, 1), round(y, 1), name, round(size * tm[0] * cm[0], 1), text))

    page.extract_text(visitor_operand_before=drop_tightening_kerns, visitor_text=keep_run)
    return runs


def _text(runs: Sequence[Run]) -> str:
    return "".join(run.text for run in runs)


def _is_bold(run: Run) -> bool:
    return any(weight in run.font for weight in _BOLD_WEIGHTS)


def _group_lines(runs: Sequence[Run]) -> list[_Line]:
    """Join runs drawn left to right along one baseline."""
    lines: list[_Line] = []
    for run in runs:
        last = lines[-1][-1] if lines else None
        if last and abs(last.y - run.y) <= _BASELINE_TOLERANCE and run.x >= last.x:
            lines[-1].append(run)
        else:
            lines.append([run])
    return lines


def _group_frames(lines: Sequence[_Line]) -> list[list[_Line]]:
    """Join lines that follow each other down the page into text frames."""
    frames: list[list[_Line]] = []
    for line in lines:
        if frames:
            last = frames[-1][-1]
            size = max(run.size for run in last + line)
            if 0 < last[0].y - line[0].y <= _MAX_LINE_GAP * size:
                frames[-1].append(line)
                continue
        frames.append([line])
    return frames


def _starts_paragraph(paragraph: str, previous: _Line, line: _Line) -> bool:
    """A wrapped line keeps its trailing space, so a line without one ended on purpose.

    The exception is a hand-broken line, which shows itself when the next line
    carries on in lower case.
    """
    opening = _text(line).lstrip()
    if opening.startswith(_BULLET):
        return True
    if _OPEN_ENDED.search(paragraph):
        return False
    if _is_bold(previous[-1]) and not _is_bold(line[0]):
        return True
    return not paragraph[-1:].isspace() and not opening[:1].islower()


def _paragraphs(lines: Sequence[_Line]) -> list[str]:
    """Undo line wrapping, keeping bullets and headings on lines of their own."""
    paragraphs = [_text(line) for line in lines[:1]]
    for previous, line in pairwise(lines):
        if _starts_paragraph(paragraphs[-1], previous, line):
            paragraphs.append(_text(line))
        elif _OPEN_ENDED.search(paragraphs[-1]):
            paragraphs[-1] += _text(line).lstrip()
        else:
            paragraphs[-1] += " " + _text(line)
    return [" ".join(paragraph.split()) for paragraph in paragraphs]


def _table_text(table: _Table, runs: Sequence[Run]) -> str:
    """One line per row, each cell named after its column."""
    cells: dict[tuple[int, int], list[Run]] = {}
    for run in sorted(runs, key=lambda item: (-item.y, item.x)):
        cells.setdefault(table.cell(run), []).append(run)

    grid = [
        [
            " ".join(_paragraphs(_group_lines(cells.get((row, column), []))))
            for column in range(len(table.columns))
        ]
        for row in range(len(table.rows))
    ]
    header, *body = grid
    return "\n".join(
        " | ".join(f"{name}: {cell}" for name, cell in zip(header, row, strict=True))
        for row in body
    )


def _is_heading(line: _Line) -> bool:
    return line[0].y > _HEADING_TOP and max(run.size for run in line) >= _HEADING_SIZE


def page_text(number: int, runs: Sequence[Run]) -> str:
    """A page's text in reading order, without its message heading."""
    band = _ARTWORK_BANDS.get(number)
    if band:
        runs = [run for run in runs if not band[0] < run.y < band[1]]

    blocks: list[tuple[float, float, str]] = []
    table = _TABLES.get(number)
    if table:
        cells = [run for run in runs if table.holds(run)]
        blocks.append((table.rows[0], table.columns[0], _table_text(table, cells)))
        runs = [run for run in runs if not table.holds(run)]

    lines = [line for line in _group_lines(runs) if not _is_heading(line)]
    for frame in _group_frames(lines):
        blocks.append((frame[0][0].y, frame[0][0].x, "\n".join(_paragraphs(frame))))
    blocks.sort(key=lambda block: (-round(block[0] / _SAME_ROW_BAND), block[1]))

    text = "\n".join(block[2] for block in blocks)
    for layer, printed in _PRINTED_AS.items():
        text = text.replace(layer, printed)
    return text


def contents(runs: Sequence[Run]) -> list[tuple[int, str, int]]:
    """Return (number, title, first PDF page) for every message listed."""
    entries = []
    for line in _group_lines(runs):
        match = _CONTENTS_ENTRY.fullmatch(_text(line).strip())
        if match:
            title = " ".join(match[2].split())
            entries.append((int(match[1]), title, int(match[3]) + _PRINTED_PAGE_OFFSET))
    if not entries:
        raise ValueError("no messages found on the contents page")
    return entries


def _is_filler(text: str) -> bool:
    """Section dividers, the notes page and the back cover carry no message text."""
    return "Development Department" in text or text == "Notes"


def _opens_message(number: int, runs: Sequence[Run]) -> bool:
    return any(run.text.strip() == f"Message {number}" for run in runs)


def messages_from_runs(pages: Mapping[int, Sequence[Run]]) -> list[Message]:
    """Build one message per contents entry, or fail if the booklet disagrees."""
    grant_page = _text(pages[_GRANT_PAGE])
    if GRANT not in grant_page or EDITION not in grant_page:
        raise ValueError(f"not the expected booklet: missing {GRANT!r} or {EDITION!r}")

    entries = contents(pages[_CONTENTS_PAGE])
    ends = [first for _, _, first in entries[1:]] + [max(pages) + 1]
    messages: list[Message] = []
    for (number, title, first), end in zip(entries, ends, strict=True):
        if not _opens_message(number, pages[first]):
            raise ValueError(f"message {number} does not open on PDF page {first}")
        texts = [page_text(page, pages[page]) for page in range(first, end)]
        text = "\n".join(text for text in texts if text and not _is_filler(text))
        messages.append(Message(number, title, text))
    return messages


def parse_booklet(content: bytes) -> list[Message]:
    """Read the booklet's PDF bytes into its messages."""
    reader = PdfReader(io.BytesIO(content))
    pages = {number: read_runs(page) for number, page in enumerate(reader.pages, start=1)}
    return messages_from_runs(pages)


class RbiFameAdapter(SourceAdapter):
    source = Source(
        source_id="rbi_fame",
        name="Financial Awareness Messages (FAME) booklet, Fourth Edition",
        publisher="Reserve Bank of India",
        domain="banking",
        url=PDF_URL,
        languages=["en"],
        license_class="reproduce-with-attribution",
        license_url=PDF_URL,
        license_quote=GRANT,
        attribution=(
            "Financial Awareness Messages (FAME), Fourth Edition, February 2024, Financial "
            "Inclusion and Development Department, Reserve Bank of India"
        ),
        retrieved_on="2026-11-01",
    )

    def collect(self, client: PoliteClient) -> Iterable[Doc]:
        if not client.robots_allows(PDF_URL):
            raise PermissionError(f"robots.txt forbids {PDF_URL}")
        page = client.get(PDF_URL)
        if page.status != 200:
            raise FetchError(f"{PDF_URL}: HTTP {page.status}")

        retrieved_on = page.fetched_at[:10]
        self.source = self.source.model_copy(update={"retrieved_on": retrieved_on})
        for message in parse_booklet(page.content):
            yield Doc(
                doc_id=f"rbi_fame-{message.number:02d}",
                source_id=self.source.source_id,
                domain=self.source.domain,
                lang="en",
                title=message.title,
                text=message.text,
                url=f"{PDF_URL}#message-{message.number}",
                retrieved_on=retrieved_on,
            )


ADAPTER = RbiFameAdapter()
