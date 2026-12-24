"""DGCA Know Your Rights, the passenger rights page: one passage per section.

This is the held-out source. Every passage keeps the page's url, so the build step
holds them out together.

The Alcohol section's table has bottle icons for values, so it holds no text to
keep. Stale wording, such as "Service Tax" in the refund section, stays verbatim,
and ``retrieved_on`` dates the snapshot. ``robots.txt`` is a 404 page, which counts
as allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag

from hinglish_search.corpus.fetch import FetchError, PoliteClient
from hinglish_search.corpus.sources import SourceAdapter
from hinglish_search.corpus.sources._html import block_lines
from hinglish_search.schema import Doc, Source

PAGE_URL = (
    "https://www.dgca.gov.in/digigov-portal/jsp/dgca/InventoryList/headerblock/knowYour/"
    "index_files/KYR_portal.html"
)


@dataclass(frozen=True)
class Passage:
    slug: str
    title: str
    text: str


def _pair_table_cells(table: Tag) -> None:
    """Put each value of a label-over-value table beside its label.

    Read row by row, "Within 7 Days" lands away from "Payment by Credit Card", and
    the passage no longer says which payment it describes. A value with no text, a
    spacer or an icon, goes with its label.
    """
    labels, values = (row.select("td") for row in table.select("tr"))
    pairs = [
        (" ".join(block_lines(label)), " ".join(block_lines(value)))
        for label, value in zip(labels, values, strict=True)
    ]
    table.clear()
    for label, value in pairs:
        if value:
            pair = Tag(name="p")
            pair.string = f"{label}: {value}"
            table.append(pair)


def _body_text(body: Tag) -> str:
    for table in body.select("table"):
        _pair_table_cells(table)
    return "\n".join(block_lines(body))


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _page_passages(group: str, page: Tag) -> list[Passage]:
    """One passage for a tab page, or one per inner section.

    Only a page made up entirely of inner sections splits. Airfare Component also
    has inner sections, but they are small lists under its own headings.
    """
    heading = page.select_one(".pName")
    name = " ".join(block_lines(heading))
    heading.parent.decompose()  # the page name and its Back link
    for link in page.select("a[data-url]"):
        link.decompose()  # "View" links

    inner_sections = page.select(':scope > [id^="innerSection"]')
    if not inner_sections or page.select(":scope > .hd1"):
        return [Passage(_slug(name), f"{group}: {name}", _body_text(page))]

    passages: list[Passage] = []
    for section in inner_sections:
        section_name = " ".join(block_lines(section))
        body = section.find_next_sibling(id=re.compile(r"^innerCotent"))
        passages.append(Passage(_slug(section_name), f"{group}: {section_name}", _body_text(body)))
    return passages


def parse_passages(html: str) -> list[Passage]:
    """Return every passage on the page, in page order."""
    soup = BeautifulSoup(html, "lxml")
    passages: list[Passage] = []
    for accordion in soup.select(".accordion_in"):
        group = " ".join(block_lines(accordion.select_one(".acc_head .left")))
        for page in accordion.select('[id^="pageContent"]'):
            passages.extend(_page_passages(group, page))
    if not passages:
        raise ValueError("no sections found; the page layout may have changed")
    return passages


class DgcaAdapter(SourceAdapter):
    source = Source(
        source_id="dgca",
        name="DGCA Know Your Rights passenger portal",
        publisher="Directorate General of Civil Aviation",
        domain="air_travel",
        url=PAGE_URL,
        languages=["en"],
        license_class="reproduce-with-attribution",
        license_url="https://www.dgca.gov.in/digigov-portal/jsp/dgca/footerLink/WebsitePolicy.jsp",
        license_quote=(
            "Material featured on this website may be reproduced free of charge. However, the "
            "material has to be reproduced accurately and not to be used in a derogatory manner "
            "or in a misleading context. Wherever the material is being published or issued to "
            "others, the source must be prominently acknowledged. However, the permission to "
            "reproduce this material shall not extend to any material which is identified as "
            "being copyright of a third party. Authorisation to reproduce such material must be "
            "obtained from the department/copyright holder concerned."
        ),
        attribution="Know Your Rights, Directorate General of Civil Aviation, Government of India",
        retrieved_on="2026-11-01",
    )

    def collect(self, client: PoliteClient) -> Iterable[Doc]:
        if not client.robots_allows(PAGE_URL):
            raise PermissionError(f"robots.txt forbids {PAGE_URL}")
        page = client.get(PAGE_URL)
        if page.status != 200:
            raise FetchError(f"{PAGE_URL}: HTTP {page.status}")

        retrieved_on = page.fetched_at[:10]
        self.source = self.source.model_copy(update={"retrieved_on": retrieved_on})
        for passage in parse_passages(page.text):
            yield Doc(
                doc_id=f"dgca-{passage.slug}",
                source_id=self.source.source_id,
                domain=self.source.domain,
                lang="en",
                title=passage.title,
                text=passage.text,
                url=PAGE_URL,
                retrieved_on=retrieved_on,
            )


ADAPTER = DgcaAdapter()
