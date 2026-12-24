"""CPGRAMS, the central grievance portal: its FAQ page, one document per question.

The FAQ has gaps of its own. Question 3 reads "lodged online on ." and question 8
"website at  In addition", because the links are missing upstream. They stay, since
text must remain verbatim.

The page lives on one url, so all its questions fall on one side of the split.
``robots.txt`` is a 404 page, which counts as allowed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from bs4 import BeautifulSoup

from hinglish_search.corpus.fetch import FetchError, PoliteClient
from hinglish_search.corpus.sources import SourceAdapter
from hinglish_search.corpus.sources._html import block_lines
from hinglish_search.schema import Doc, Source

FAQ_URL = "https://pgportal.gov.in/Home/Faq"  # www has a certificate name mismatch

_NUMBERED_QUESTION = re.compile(r"(\d+)\.\s*(.+)")


def parse_faq(html: str) -> list[tuple[int, str, str]]:
    """Return (number, question, answer) for every question on the page."""
    soup = BeautifulSoup(html, "lxml")
    entries: list[tuple[int, str, str]] = []
    for card in soup.select("#accordion > .card"):
        heading = " ".join(block_lines(card.select_one(".card-header")))
        match = _NUMBERED_QUESTION.fullmatch(heading)
        if match is None:
            raise ValueError(f"expected a numbered question, found {heading!r}")
        answer = "\n".join(block_lines(card.select_one(".card-body")))
        entries.append((int(match[1]), match[2], answer))
    if not entries:
        raise ValueError("no questions found; the page layout may have changed")
    return entries


class CpgramsAdapter(SourceAdapter):
    source = Source(
        source_id="cpgrams",
        name="CPGRAMS grievance portal FAQ",
        publisher="Department of Administrative Reforms and Public Grievances",
        domain="grievances",
        url=FAQ_URL,
        languages=["en"],
        license_class="reproduce-with-attribution",
        license_url="https://pgportal.gov.in/Home/WebsitePolicies",
        license_quote=(
            "Material featured on this Website may be reproduced free of charge. However, the "
            "material has to be reproduced accurately and not to be used in a derogatory manner "
            "or in a misleading context. Wherever the material is being published or issued to "
            "others, the source must be prominently acknowledged. However, the permission to "
            "reproduce this material shall not extend to any material which is identified as "
            "being copyright of a third party. Authorization to reproduce such material must be "
            "obtained from the departments/copyright holders concerned."
        ),
        attribution=(
            "CPGRAMS FAQ, Department of Administrative Reforms and Public Grievances, "
            "Government of India"
        ),
        retrieved_on="2026-11-01",
    )

    def collect(self, client: PoliteClient) -> Iterable[Doc]:
        if not client.robots_allows(FAQ_URL):
            raise PermissionError(f"robots.txt forbids {FAQ_URL}")
        page = client.get(FAQ_URL)
        if page.status != 200:
            raise FetchError(f"{FAQ_URL}: HTTP {page.status}")

        retrieved_on = page.fetched_at[:10]
        self.source = self.source.model_copy(update={"retrieved_on": retrieved_on})
        for number, question, answer in parse_faq(page.text):
            yield Doc(
                doc_id=f"cpgrams-{number:02d}",
                source_id=self.source.source_id,
                domain=self.source.domain,
                lang="en",
                title=question,
                text=answer,
                url=FAQ_URL,
                retrieved_on=retrieved_on,
            )


ADAPTER = CpgramsAdapter()
