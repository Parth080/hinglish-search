"""PIB on trimmed real pages, KCC on an invented fixture. Nothing here touches the network."""

import json
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest
from bs4 import BeautifulSoup

from hinglish_search.corpus.fetch import FetchError, Page, PoliteClient
from hinglish_search.corpus.sources import SourceAdapter, kcc, pib
from hinglish_search.corpus.sources.pib import Line, Section

FIXTURES = Path(__file__).parent / "fixtures" / "pib_kcc"
FETCHED_AT = "2026-11-01T10:00:00Z"
FAQ_LIST = pib.LIST_URLS["faq"]
FACTSHEET_LIST = pib.LIST_URLS["factsheet"]


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def page_from(html: str) -> Page:
    return Page(
        url="https://www.pib.gov.in/page",
        status=200,
        content=html.encode(),
        content_type="text/html",
        fetched_at=FETCHED_AT,
        from_cache=False,
    )


def detail_from(name: str, kind: pib.Kind, page_id: str) -> pib.Detail:
    return pib.parse_detail(page_from(fixture(name)), kind, page_id)


def lines_from(html: str) -> list[Line]:
    return pib._read_lines(BeautifulSoup(html, "lxml").body.children)


class FakePib:
    """Serves the fixture site and remembers every request."""

    def __init__(self, robots: str = "<html>placeholder</html>") -> None:
        self.robots = robots
        self.gets: list[str] = []
        self.posts: list[dict[str, list[str]]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/robots.txt":
            kind = "text/html" if self.robots.startswith("<") else "text/plain"
            return httpx.Response(200, text=self.robots, headers={"content-type": kind})
        if path in ("/Viewfaq.aspx", "/AllFactsheet.aspx"):
            return self._list(request, "faq" if path == "/Viewfaq.aspx" else "factsheet")
        self.gets.append(str(request.url))
        page_id = dict(request.url.params).get("NoteId") or dict(request.url.params).get("Id")
        name = f"faq_{page_id}.html" if "Faq" in path else f"factsheet_{page_id}.html"
        if not (FIXTURES / name).exists():
            return httpx.Response(404)
        return httpx.Response(200, content=(FIXTURES / name).read_bytes())

    def _list(self, request: httpx.Request, kind: str) -> httpx.Response:
        year = "2026"
        if request.method == "POST":
            form = parse_qs(request.content.decode(), keep_blank_values=True)
            self.posts.append(form)
            year = form[pib.YEAR_FIELD][0]
        return httpx.Response(200, content=(FIXTURES / f"{kind}_list_{year}.html").read_bytes())


def polite(tmp_path: Path, handler) -> PoliteClient:
    return PoliteClient(
        cache_dir=tmp_path / "cache",
        delay_seconds=0,
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )


@pytest.fixture
def small_allow_list(monkeypatch):
    """Only what the fixture site can serve, plus a ministry page to tempt the rule."""
    monkeypatch.setattr(
        pib,
        "CITIZEN_PAGES",
        {
            "faq": {
                "158727": "Vendors apply.",
                "154252": "Villages connect.",
                "160389": "A ministry page must lose even if someone lists it here.",
            },
            "factsheet": {"151039": "Owners verify.", "149254": "This one is not signed."},
        },
    )


# PIB: the licence rule


def test_faq_list_keeps_the_heading_of_each_page():
    pages = pib.parse_listing(fixture("faq_list_2026.html"), "faq")
    headings = {page.page_id: page.listed_under for page in pages}
    assert headings["160389"] == "Ministry of Finance"
    assert headings["158727"] == "PIB Backgrounder"


def test_a_ministry_faq_is_refused_even_if_someone_allows_it(monkeypatch):
    monkeypatch.setitem(pib.CITIZEN_PAGES["faq"], "160389", "Should not matter.")
    page = pib.ListedPage("faq", "160389", "GST refunds", "Ministry of Finance")
    assert pib.reject_listed(page) == "listed under Ministry of Finance, not PIB Backgrounder"


def test_a_faq_with_no_heading_is_refused():
    page = pib.ListedPage("faq", "158727", "PM SVANidhi")
    assert "no heading" in pib.reject_listed(page)


def test_factsheets_are_decided_by_their_signature():
    signed = detail_from("factsheet_151039.html", "factsheet", "151039")
    unsigned = detail_from("factsheet_149254.html", "factsheet", "149254")
    page = pib.ListedPage("factsheet", "151039", "IMEI Tampering")
    assert signed.signed and not unsigned.signed
    assert pib.reject_signature(page, signed) is None
    assert pib.reject_signature(page, unsigned) == "not signed PIB Research"


@pytest.mark.parametrize(
    ("sign_off", "signed"),
    [("PIB Research", True), ("PIB RESEARCH", True), ("SK/M", False), ("PIB Delhi", False)],
)
def test_only_pib_research_counts_as_a_signature(sign_off, signed):
    html = factsheet_html("Title", f"<p>Body text.</p><p><strong>{sign_off}</strong></p>")
    assert pib.parse_detail(page_from(html), "factsheet", "1").signed is signed


@pytest.mark.parametrize(
    "note_id",
    [
        *(str(number) for number in range(160387, 160401)),  # GST FAQs under Finance
        "153291",  # under Culture
        "159679",  # Ken-Betwa
        "157582",  # GDP series
        "159824",  # GDP estimates
        "158414",  # Great Nicobar
    ],
)
def test_named_exclusions_are_not_on_the_allow_list(note_id):
    assert note_id not in pib.CITIZEN_PAGES["faq"]


def test_the_quoting_factsheet_stays_off_the_allow_list():
    assert "150699" not in pib.CITIZEN_PAGES["factsheet"]


def test_every_allowed_page_records_why():
    for pages in pib.CITIZEN_PAGES.values():
        for reason in pages.values():
            assert reason.endswith(".") and len(reason) > 20


def test_reviews_record_a_reason_for_every_listed_page(tmp_path, small_allow_list):
    with polite(tmp_path, FakePib()) as client:
        reviews = {review.page.page_id: review for review in pib.review_pages(client)}

    assert reviews["158727"].allowed
    assert reviews["158727"].reason == "Listed under PIB Backgrounder. Vendors apply."
    assert reviews["151039"].reason == "Signed PIB Research. Owners verify."
    assert not reviews["160389"].allowed
    assert "Ministry of Finance" in reviews["160389"].reason
    assert not reviews["153291"].allowed  # the Ministry of Culture FAQ, from a postback year
    assert "Ministry of Culture" in reviews["153291"].reason
    assert reviews["149254"].reason == "not signed PIB Research"
    for rejected in ("159679", "158414", "157582", "150991"):
        assert reviews[rejected].reason == "not on the reviewed list of citizen pages"


def test_refused_pages_are_never_fetched_and_press_releases_never_read(tmp_path, small_allow_list):
    site = FakePib()
    with polite(tmp_path, site) as client:
        list(pib.ADAPTER.collect(client))
    fetched = " ".join(site.gets)
    assert "160389" not in fetched and "159679" not in fetched and "153291" not in fetched
    assert "PressRelease" not in fetched


def test_a_reviewed_page_gone_from_the_lists_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(pib, "CITIZEN_PAGES", {"faq": {"999999": "Gone."}, "factsheet": {}})
    with polite(tmp_path, FakePib()) as client, pytest.raises(ValueError, match="999999"):
        pib.review_pages(client)


def test_robots_are_respected(tmp_path, small_allow_list):
    site = FakePib(robots="User-agent: *\nDisallow: /\n")
    with polite(tmp_path, site) as client, pytest.raises(PermissionError):
        list(pib.ADAPTER.collect(client))
    assert not site.gets and not site.posts


# PIB: reading the lists


def test_other_years_come_from_a_postback_that_is_cached(tmp_path):
    site = FakePib()
    with polite(tmp_path, site) as client:
        first = pib.list_pages(client, "faq")
        again = pib.list_pages(client, "faq")

    assert first == again
    assert [form[pib.YEAR_FIELD] for form in site.posts] == [["2025"], ["2024"]]
    assert site.posts[0]["__VIEWSTATE"] == ["view-state-faq-2026"]
    assert site.posts[0]["__EVENTVALIDATION"] == ["event-validation-faq-2026"]
    assert site.posts[0]["__EVENTTARGET"] == [pib.YEAR_FIELD]
    assert {"154252", "153291", "158727"} <= {page.page_id for page in first}


def test_postbacks_wait_their_turn_like_any_other_request(tmp_path):
    sleeps: list[float] = []
    client = PoliteClient(
        cache_dir=tmp_path / "cache",
        delay_seconds=2.0,
        transport=httpx.MockTransport(FakePib()),
        sleep=sleeps.append,
    )
    with client:
        pib.list_pages(client, "faq")
    assert len(sleeps) == 2


def test_a_failed_postback_is_an_error_and_is_not_cached(tmp_path):
    calls = []

    def handler(request):
        if request.method == "POST":
            calls.append(1)
            return httpx.Response(500)
        return httpx.Response(200, content=(FIXTURES / "faq_list_2026.html").read_bytes())

    with polite(tmp_path, handler) as client:
        with pytest.raises(FetchError, match="year=2025"):
            pib.list_pages(client, "faq")
        with pytest.raises(FetchError):
            pib.list_pages(client, "faq")
    assert len(calls) == 2


def test_factsheet_list_is_read_across_years(tmp_path):
    with polite(tmp_path, FakePib()) as client:
        pages = pib.list_pages(client, "factsheet")
    assert {page.page_id for page in pages} == {"151039", "150991", "149254"}
    assert all(page.listed_under == "" for page in pages)


# PIB: reading a page


def sections_of(name: str, page_id: str) -> list[Section]:
    return pib.split_questions(detail_from(name, "faq", page_id).lines)


def test_questions_lose_their_numbers_and_answers_stay_verbatim():
    sections = sections_of("faq_158727.html", "158727")
    assert [section.heading for section in sections] == [
        "What is PM SVANidhi?",
        "Why was it introduced?",
    ]
    assert sections[0].text == (
        "PM SVANidhi is a Central Sector Scheme supporting street vendors through affordable "
        "working capital, financial inclusion and social protection measures."
    )


@pytest.mark.parametrize(
    ("name", "page_id"),
    [
        ("faq_158727.html", "158727"),
        ("faq_158728.html", "158728"),
        ("faq_155252.html", "155252"),
        ("faq_159183.html", "159183"),
        ("faq_154252.html", "154252"),
        ("faq_158511.html", "158511"),
    ],
)
def test_references_and_sign_offs_are_not_answers(name, page_id):
    for section in sections_of(name, page_id):
        for leftover in ("Reference", "संदर्भ", "Click", "PIB Research", "पीआईबी", "http", "***"):
            assert leftover not in section.text


def test_a_question_sharing_a_paragraph_with_an_answer_still_splits():
    sections = {s.heading: s.text for s in sections_of("faq_155252.html", "155252")}
    assert sections["Which notification will notify the revised GST rates?"].endswith(
        "These notifications are available on the CBIC website."
    )
    tax_rate = (
        "What will be the applicable rate of tax if goods or services were supplied before "
        "the GST rate change, but the invoice was issued later?"
    )
    assert sections[tax_rate].startswith("In such cases, the “time of supply” rules")


def test_a_section_title_is_neither_a_question_nor_part_of_an_answer():
    sections = sections_of("faq_159183.html", "159183")
    assert [section.heading for section in sections] == [
        "Is ethanol a new fuel that India invented or rushed into?",
        "How did India move to 20 percent blending so quickly?",
        (
            "Why can't I simply choose between pure petrol, E10 and E20 at the pump, "
            "like I choose premium fuel?"
        ),
    ]
    assert not any("Vehicle Compatibility" in section.text for section in sections)


def test_the_introduction_before_the_first_question_is_left_out():
    assert not any(
        "clarifications" in section.text for section in sections_of("faq_159183.html", "159183")
    )


def test_a_table_keeps_each_row_on_one_line():
    answer = sections_of("faq_159183.html", "159183")[1].text
    assert "\n2020-21 | ~8.1%\n" in answer
    assert "Ethanol Supply Year | Blending Achieved" in answer


def test_question_and_answer_labels_are_layout():
    sections = sections_of("faq_154252.html", "154252")
    assert sections[0].heading == "What is the BharatNet project?"
    assert sections[0].text.startswith("BharatNet is an ambitious project")
    assert sections[1].heading == "What is the current status of BharatNet implementation?"
    assert sections[1].text.startswith("As of 19th March 2025")  # its "A:" stood on its own line


def test_a_question_starting_with_q_keeps_its_first_letter():
    lines = [Line("Qualifying age for the scheme?", bold=True), Line("Eighteen years and over.")]
    assert pib.split_questions(lines)[0].heading == "Qualifying age for the scheme?"


def test_a_number_inside_a_question_stays():
    lines = [Line("Can I use Form 16. after March?", bold=True), Line("Yes, until the due date.")]
    assert pib.split_questions(lines)[0].heading == "Can I use Form 16. after March?"


def test_a_plain_question_inside_an_answer_stays_in_that_answer():
    lines = [
        Line("Who may apply?", bold=True),
        Line("Why does it matter who applies?"),
        Line("Because the scheme is for street vendors."),
    ]
    assert pib.split_questions(lines) == [
        Section(
            "Who may apply?",
            "Why does it matter who applies?\nBecause the scheme is for street vendors.",
        )
    ]


def test_a_label_in_the_middle_of_an_answer_stays():
    lines = [Line("1. What is it?", bold=True), Line("See Schedule A: rates and limits.")]
    assert pib.split_questions(lines)[0].text == "See Schedule A: rates and limits."


def test_questions_can_be_list_items():
    sections = sections_of("faq_158511.html", "158511")
    assert sections[0].heading == "What is the Viksit Bharat-G RAM G Act, 2025?"
    assert len(sections) == 2


def test_hindi_questions_split_the_same_way():
    sections = sections_of("faq_158728.html", "158728")
    assert sections[0].heading == "पीएम स्वनिधि क्या है?"
    assert len(sections) == 2


def test_factsheets_split_by_heading_and_drop_the_tagline():
    lines = detail_from("factsheet_151039.html", "factsheet", "151039").lines
    sections = pib.split_passages(lines)
    assert [section.heading for section in sections] == [
        "India's Growing Digital Ecosystem and the Need for Secure Devices",
        "What is Unlawful Tampering of an IMEI",  # inside a one-cell box
        "Understanding IMEI",
    ]
    assert not any("Threat to Digital Sovereignty" in section.text for section in sections)
    assert "How can users find their IMEI?" in sections[2].text


def test_a_white_banner_is_a_heading_without_bold():
    lines = lines_from('<p><span style="color:white">Key Milestones</span></p><p>Body text.</p>')
    assert pib.split_passages(lines) == [Section("Key Milestones", "Body text.")]


def test_a_white_background_is_not_a_banner():
    lines = lines_from('<p><span style="background-color:white">Plain line</span></p>')
    assert lines == [Line("Plain line")]


def test_a_tag_inside_a_word_does_not_split_it():
    assert lines_from("<p>Mahatma Gandhi NREG<b>A</b> works</p>")[0].text == (
        "Mahatma Gandhi NREGA works"
    )


def test_list_marks_are_not_headings():
    lines = [
        Line("Section", bold=True),
        Line("• A bold bullet", bold=True),
        Line("ग) 65+ विश्वविद्यालय", bold=True),
        Line("Closing sentence in bold.", bold=True),
    ]
    body = "• A bold bullet\nग) 65+ विश्वविद्यालय\nClosing sentence in bold."
    assert pib.split_passages(lines) == [Section("Section", body)]


def test_a_list_item_in_bold_is_not_a_heading():
    lines = [Line("Section", bold=True), Line("A bold item", bold=True, in_list=True)]
    assert pib.split_passages(lines) == [Section("Section", "A bold item")]


def test_a_lone_unfinished_line_before_the_first_heading_is_a_tagline():
    lines = [Line("National Helpline for Citizens"), Line("Heading", bold=True), Line("Body.")]
    assert pib.split_passages(lines) == [Section("Heading", "Body.")]


def test_the_page_ends_at_the_release_id_even_without_a_sign_off():
    html = factsheet_html("Title", "<p>Body text.</p>", ((pib.HINDI_LABEL, "2"),))
    lines = pib.parse_detail(page_from(html), "factsheet", "1").lines
    assert [line.text for line in lines] == ["Body text."]


def test_a_finished_sentence_before_the_first_heading_is_a_passage():
    lines = [Line("An opening sentence."), Line("Heading", bold=True), Line("Body.")]
    assert pib.split_passages(lines)[0] == Section("", "An opening sentence.")


# PIB: pairing


def docs_for(kind, english, hindi):
    return list(pib.build_docs(kind, english, hindi))


def detail_with(page_id: str, count: int, title: str = "Title") -> pib.Detail:
    lines = []
    for number in range(1, count + 1):
        lines += [Line(f"Heading {number}", bold=True), Line(f"Passage number {number}.")]
    return pib.Detail(
        page_id, f"https://pib/{page_id}", title, tuple(lines), True, (), "2026-11-01"
    )


def test_equal_pages_pair_by_position():
    english = detail_from("faq_158727.html", "faq", "158727")
    hindi = detail_from("faq_158728.html", "faq", "158728")
    docs = docs_for("faq", english, hindi)

    assert [doc.lang for doc in docs] == ["en", "en", "hi", "hi"]
    assert docs[0].pair_key == docs[2].pair_key == "pib-faq-158727-01"
    assert docs[1].pair_key == docs[3].pair_key == "pib-faq-158727-02"
    assert docs[0].doc_id != docs[2].doc_id
    assert docs[2].doc_id == "pib-faq-158728-01"


def test_unequal_pages_stay_unpaired_on_both_sides():
    docs = docs_for("factsheet", detail_with("1", 2), detail_with("2", 3))
    assert len(docs) == 5
    assert all(doc.pair_key is None for doc in docs)


def test_unequal_twins_share_the_english_url_so_the_split_keeps_them_together():
    english = detail_with("1", 2)
    hindi = detail_with("2", 3)
    docs = docs_for("factsheet", english, hindi)
    assert {doc.lang for doc in docs} == {"en", "hi"}
    assert {doc.url for doc in docs} == {english.url}


def test_equal_twins_keep_their_own_urls_because_pair_keys_join_them():
    english = detail_with("1", 2)
    hindi = detail_with("2", 2)
    docs = docs_for("factsheet", english, hindi)
    assert {doc.lang: doc.url for doc in docs} == {"en": english.url, "hi": hindi.url}


def test_a_page_with_no_twin_stays_unpaired():
    docs = docs_for("factsheet", detail_with("1", 2), None)
    assert len(docs) == 2
    assert all(doc.pair_key is None and doc.lang == "en" for doc in docs)


def test_every_document_on_a_page_shares_the_page_url():
    docs = docs_for("faq", detail_from("faq_158727.html", "faq", "158727"), None)
    assert {doc.url for doc in docs} == {
        "https://www.pib.gov.in/FaqDetails.aspx?NoteId=158727&ModuleId=4"
    }


def test_titles_carry_the_page_so_a_document_stands_alone():
    docs = docs_for("faq", detail_from("faq_158727.html", "faq", "158727"), None)
    assert docs[1].title == (
        "PM SVANidhi: Advancing Financial Inclusion for Street Vendors: Why was it introduced?"
    )


def test_a_heading_that_repeats_the_page_title_is_not_doubled():
    detail = detail_with("1", 0, title="National Academic Depository (NAD)")
    section = Section("National Academic Depository (NAD): Process Flow", "Text.")
    assert pib._doc_title(detail, section) == section.heading


def test_a_passage_with_no_heading_takes_the_page_title():
    assert pib._doc_title(detail_with("1", 0), Section("", "Text.")) == "Title"


def test_documents_carry_source_domain_and_snapshot_date():
    doc = docs_for("factsheet", detail_with("1", 1), None)[0]
    assert (doc.source_id, doc.domain, doc.adapted) == ("pib", "schemes", False)
    assert doc.retrieved_on == "2026-11-01"


def test_a_page_that_yields_nothing_is_an_error():
    empty = pib.Detail("1", "https://pib/1", "Title", (), True, (), "2026-11-01")
    with pytest.raises(ValueError, match="layout"):
        docs_for("faq", empty, None)


def factsheet_html(title: str, body: str, links: tuple[tuple[str, str], ...] = ()) -> str:
    anchors = "".join(
        f"<a href='https://pib.gov.in/FactsheetDetails.aspx?Id={page_id}'>{label}</a>"
        for label, page_id in links
    )
    block = f'<div class="ReleaseLang">{anchors}</div>' if links else ""
    return (
        f'<html><body><div><h2 class="pageHead">{title}</h2><div>date</div>{body}'
        f'<p><span id="ContentPlaceHolder1_ReleaseId">(Id)</span></p>{block}</div></body></html>'
    )


def serve_pages(pages: dict[str, str]):
    def handler(request):
        return httpx.Response(200, text=pages[dict(request.url.params)["Id"]])

    return handler


def twin_of(tmp_path, links, pages) -> pib.Detail | None:
    english = pib.Detail("1", "https://pib/1", "English title", (), True, links, "2026-11-01")
    with polite(tmp_path, serve_pages(pages)) as client:
        return pib._hindi_twin(client, "factsheet", english)


def test_the_hindi_page_that_links_back_is_the_twin(tmp_path):
    pages = {
        "2": factsheet_html("दूसरा पृष्ठ", "", ((pib.ENGLISH_LABEL, "99"),)),
        "3": factsheet_html("हिंदी पृष्ठ", "", ((pib.ENGLISH_LABEL, "1"),)),
    }
    links = ((pib.HINDI_LABEL, "2"), (pib.HINDI_LABEL, "3"), ("Kannada", "4"))
    assert twin_of(tmp_path, links, pages).page_id == "3"


def test_a_hindi_page_that_belongs_to_another_english_page_is_refused(tmp_path):
    pages = {"2": factsheet_html("दूसरा पृष्ठ", "", ((pib.ENGLISH_LABEL, "99"),))}
    assert twin_of(tmp_path, ((pib.HINDI_LABEL, "2"),), pages) is None


def test_a_hindi_page_listing_no_languages_counts(tmp_path):
    pages = {"2": factsheet_html("हिंदी पृष्ठ", "")}
    assert twin_of(tmp_path, ((pib.HINDI_LABEL, "2"),), pages).page_id == "2"


def test_a_link_back_beats_a_page_with_no_links(tmp_path):
    pages = {
        "2": factsheet_html("पहला पृष्ठ", ""),
        "3": factsheet_html("हिंदी पृष्ठ", "", ((pib.ENGLISH_LABEL, "1"),)),
    }
    links = ((pib.HINDI_LABEL, "2"), (pib.HINDI_LABEL, "3"))
    assert twin_of(tmp_path, links, pages).page_id == "3"


def test_a_hindi_label_on_an_english_page_is_refused(tmp_path):
    pages = {"2": factsheet_html("Not translated", "", ((pib.ENGLISH_LABEL, "1"),))}
    assert twin_of(tmp_path, ((pib.HINDI_LABEL, "2"),), pages) is None


def test_other_languages_are_ignored(tmp_path):
    assert twin_of(tmp_path, (("Kannada", "4"),), {}) is None


# PIB: the whole adapter


def test_collect_yields_paired_documents_for_allowed_pages_only(tmp_path, small_allow_list):
    with polite(tmp_path, FakePib()) as client:
        docs = list(pib.ADAPTER.collect(client))

    pages = {doc.doc_id.rsplit("-", 1)[0] for doc in docs}
    assert pages == {
        "pib-faq-158727",
        "pib-faq-158728",
        "pib-faq-154252",
        "pib-factsheet-151039",
        "pib-factsheet-151040",
    }
    english_bharatnet = [doc for doc in docs if "154252" in doc.doc_id]
    assert all(doc.lang == "en" and doc.pair_key is None for doc in english_bharatnet)
    hindi = [doc for doc in docs if doc.lang == "hi"]
    assert hindi and all(doc.pair_key for doc in hindi)
    assert len({doc.doc_id for doc in docs}) == len(docs)


def test_the_source_record_is_the_pib_grant():
    source = pib.ADAPTER.source
    assert isinstance(pib.ADAPTER, SourceAdapter)
    assert (source.source_id, source.domain) == ("pib", "schemes")
    assert source.license_class == "reproduce-with-attribution"
    assert "shall not extend to any third-party material" in source.license_quote
    assert pib.ADAPTER.enabled_by_default


# KCC: rows


def kcc_rows() -> list[dict[str, str]]:
    return json.loads(fixture("kcc_rows.json"))["records"]


def kcc_docs():
    return list(kcc.build_docs((row, "2026-11-01") for row in kcc_rows()))


def row(answer: str, question: str = "a question", query_type: str = "Plant Protection"):
    return {"QueryType": query_type, "QueryText": question, "KccAns": answer}


def test_only_stand_alone_answers_survive_the_fixture():
    docs = kcc_docs()
    assert len(docs) == 4
    assert sorted(doc.lang for doc in docs) == ["en", "en", "hi", "hi"]


@pytest.mark.parametrize(
    "answer",
    [
        "na",
        "NA",
        "your registration process successfully completed",
        "your sms registration process successfully completed.",
        "all information provided - thanks for calling in kisan call centre",
        "suggested: all information provided thanks for calling in kisan call center",
        "thanx for calling kisaan call center, please call again for any other query",
        "किसान कॉल सेंटर में कॉल करने के लिए आपका बहुत बहुत धन्यवाद किसान भाई",
        "blank call received from the farmer at the centre during the evening",
        "call disconnected by the farmer before the query could be understood",
        "answer given in details to the farmer on this subject during the call",
        "told him to call after 10 am as the expert will be available from that time",
        "for more information please contact your nearest agriculture extension officer",
        "गेहूं की फसल में ???? का छिड़काव करें और ??? को पानी में मिलाकर डालें",
    ],
)
def test_call_notes_are_not_documents(answer):
    assert kcc.row_to_doc(row(answer), "2026-11-01") is None


def test_a_referral_with_real_advice_stays():
    answer = (
        "Spray mancozeb at 2 grams per litre of water at the first sign of blight, repeat after "
        "ten days, keep the field drained, and contact your nearest extension officer afterwards."
    )
    assert kcc.row_to_doc(row(answer), "2026-11-01") is not None


@pytest.mark.parametrize("query_type", ["Weather", "Market Information", "\tweather"])
def test_weather_and_market_rows_expire(query_type):
    answer = "Light rain is expected over the next three days, so delay spraying for now."
    assert kcc.row_to_doc(row(answer, query_type=query_type), "2026-11-01") is None


def test_a_row_without_a_question_is_dropped():
    answer = "Spray imidacloprid at 0.5 ml per litre of water in the evening hours."
    assert kcc.row_to_doc(row(answer, question=" "), "2026-11-01") is None


def test_field_names_match_without_case():
    answer = "Spray imidacloprid at 0.5 ml per litre of water in the evening hours."
    lower = {"querytype": "Plant Protection", "querytext": "aphids", "kccans": answer}
    assert kcc.row_to_doc(lower, "2026-11-01").title == "aphids"


def test_a_repeated_answer_makes_one_document():
    answers = [doc.text for doc in kcc_docs()]
    assert len(answers) == len(set(answers))
    assert sum("imidacloprid" in answer for answer in answers) == 1


def test_answers_differing_only_in_case_are_repeats():
    answer = "Spray imidacloprid at 0.5 ml per litre of water in the evening hours."
    rows = [(row(answer), "2026-11-01"), (row(answer.upper()), "2026-11-01")]
    assert len(list(kcc.build_docs(rows))) == 1


def test_each_row_is_its_own_page_and_is_marked_adapted():
    docs = kcc_docs()
    assert len({doc.url for doc in docs}) == len(docs)
    assert all(doc.url.startswith(f"{kcc.RESOURCE_URL}#row-") for doc in docs)
    assert all(doc.adapted for doc in docs)
    assert all(doc.source_id == "kcc" and doc.domain == "agriculture" for doc in docs)


# KCC: language


@pytest.mark.parametrize(
    ("answer", "language"),
    [
        ("गेहूं की फसल में यूरिया का छिड़काव करें", "hi"),
        ("Spray neem oil on the leaves of the crop", "en"),
        ("spray of dimethoate 30% ec 2 ml per liter water", "en"),
        ("कापूस पिकावर औषध फवारणी करावी आणि शेत स्वच्छ ठेवावे", None),  # Marathi
        ("நெல் பயிரில் மருந்து தெளிக்கவும்", None),  # Tamil
        ("aloo ki fasal me dawa ka chidkav kare", None),  # Hindi in Roman letters
        ("12345 67890", None),
    ],
)
def test_answer_language(answer, language):
    assert kcc.answer_language(answer) == language


# KCC: scrubbing


@pytest.mark.parametrize(
    ("text", "kept", "gone"),
    [
        ("call me on 9000000001 today", "call me on [number] today", "9000000001"),
        ("+91 90000 00001 is my number", "[number] is my number", "90000"),
        ("helpline 1800-000-0000 is free", "helpline [number] is free", "1800"),
        ("office 0755-0000000 is open", "office [number] is open", "0755"),
        ("९००००००००१ पर कॉल करें", "[number] पर कॉल करें", "९"),
        ("mail test.kisan@example.com now", "mail [email] now", "example"),
    ],
)
def test_contact_details_are_scrubbed(text, kept, gone):
    scrubbed = kcc.scrub(text)
    assert scrubbed == kept
    assert gone not in scrubbed


def test_doses_and_dates_survive_scrubbing():
    text = "NPK 19:19:19 at 2.5 kg per 100 litres on 12-03-2022"
    assert kcc.scrub(text) == text


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("Farmer name: Testa Kumari asked about urea", "Testa"),
        ("farmer's name Testa asked about urea", "Testa"),
        ("my name is Testa Kumari", "Kumari"),
        ("mera naam Testa hai", "Testa"),
        ("Shri Testa Kumar asked about urea", "Testa"),
        ("मेरा नाम रीता देवी है", "रीता"),
        ("किसान का नाम : रुस्तम अंसारी", "अंसारी"),
        ("श्रीमती रीता देवी धान में खाद डालें", "देवी"),
    ],
)
def test_names_after_a_cue_are_scrubbed_whole(text, name):
    scrubbed = kcc.scrub(text)
    assert name not in scrubbed
    assert kcc.NAME_MARK in scrubbed


def test_vowel_signs_do_not_leave_part_of_a_hindi_name_behind():
    assert "ुस्तम" not in kcc.scrub("पिता का नाम : रुस्तम अंसारी")


def test_ordinary_words_are_left_alone():
    text = "Information about the name of a good variety of wheat"
    assert kcc.scrub(text) == text


def test_the_fixture_query_is_scrubbed_in_the_document():
    docs = kcc_docs()
    insurance = next(doc for doc in docs if "insurance" in doc.title)
    assert "Testa" not in insurance.title and "9000000001" not in insurance.title
    assert "1800" not in insurance.text
    greeting = next(doc for doc in docs if "यूरिया" in doc.text)
    assert "रीता" not in greeting.title and "रीता" not in greeting.text


@pytest.mark.parametrize(
    "answer",
    [
        "किसान आवेदन की स्थिति किसान का नाम : टेस्टा पिता का नाम : नमूना राज्य : नमूना जिला : नमूना",
        "Status of application for the farmer: mobile no: ******0001 and state is sample only",
        "Registration No: 000000 was accepted for the instalment under the scheme this year",
        "आवेदन संख्या : 00000 स्वीकार की गई है और किस्त जल्द ही खाते में आ जाएगी",
    ],
)
def test_one_persons_record_is_dropped_not_scrubbed(answer):
    assert kcc.row_to_doc(row(answer), "2026-11-01") is None


def test_a_generic_mention_of_aadhaar_is_not_a_record():
    answer = "Link your bank account with your aadhaar card at the branch to get the instalment."
    assert kcc.row_to_doc(row(answer), "2026-11-01") is not None


# KCC: the API


SECRET = "not-a-real-key"


def api_handler(total: int, seen: list[httpx.URL], records=()):
    def handler(request):
        seen.append(request.url)
        return httpx.Response(200, json={"status": "ok", "total": total, "records": list(records)})

    return handler


def test_pages_are_spread_across_the_whole_table(tmp_path, monkeypatch):
    monkeypatch.setattr(kcc, "MAX_PAGES", 4)
    seen: list[httpx.URL] = []
    with polite(tmp_path, api_handler(40_000, seen)) as client:
        assert list(kcc.iter_rows(client)) == []
    assert [url.params["offset"] for url in seen] == ["0", "10000", "20000", "30000"]


def test_a_small_table_is_read_page_by_page(tmp_path):
    seen: list[httpx.URL] = []
    with polite(tmp_path, api_handler(2500, seen)) as client:
        list(kcc.iter_rows(client))
    assert [url.params["offset"] for url in seen] == ["0", "1000", "2000"]


def test_rows_arrive_with_the_date_they_were_fetched(tmp_path):
    seen: list[httpx.URL] = []
    handler = api_handler(1, seen, [row("x")])
    with polite(tmp_path, handler) as client:
        rows = list(kcc.iter_rows(client))
    assert rows[0][0]["QueryText"] == "a question"
    assert len(rows[0][1]) == 10  # an ISO date


def test_an_api_refusal_is_an_error(tmp_path):
    def handler(request):
        return httpx.Response(403, json={"error": "Authorization field missing"})

    with polite(tmp_path, handler) as client, pytest.raises(FetchError, match="403"):
        list(kcc.iter_rows(client))


def test_a_failed_status_in_the_body_is_an_error(tmp_path):
    def handler(request):
        return httpx.Response(200, json={"status": "error", "message": "invalid key"})

    with polite(tmp_path, handler) as client, pytest.raises(FetchError, match="invalid key"):
        list(kcc.iter_rows(client))


def adapter_with(tmp_path, handler) -> kcc.KccAdapter:
    return kcc.KccAdapter(transport=httpx.MockTransport(handler), cache_dir=tmp_path / "api")


def robots_client(tmp_path, body: str = "") -> PoliteClient:
    status = 200 if body else 404

    def handler(request):
        return httpx.Response(status, text=body, headers={"content-type": "text/plain"})

    return PoliteClient(
        cache_dir=tmp_path / "robots",
        delay_seconds=0,
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )


def test_collect_sends_the_key_but_writes_it_nowhere(tmp_path, monkeypatch):
    monkeypatch.setenv(kcc.API_KEY_ENV, SECRET)
    seen: list[httpx.URL] = []
    adapter = adapter_with(tmp_path, api_handler(len(kcc_rows()), seen, kcc_rows()))
    with robots_client(tmp_path) as client:
        docs = list(adapter.collect(client))

    assert len(docs) == 4
    assert seen[0].params["api-key"] == SECRET
    assert seen[0].host == kcc.API_HOST
    written = [path for path in (tmp_path / "api").rglob("*") if path.is_file()]
    assert written
    assert not any(SECRET.encode() in path.read_bytes() for path in written)


def test_an_error_message_does_not_carry_the_key(tmp_path, monkeypatch):
    monkeypatch.setenv(kcc.API_KEY_ENV, SECRET)
    adapter = adapter_with(tmp_path, lambda request: httpx.Response(403, text="{}"))
    with robots_client(tmp_path) as client, pytest.raises(FetchError) as caught:
        list(adapter.collect(client))
    assert SECRET not in str(caught.value)


def test_the_key_goes_to_the_api_host_alone():
    seen: list[httpx.Request] = []

    def inner(request):
        seen.append(request)
        return httpx.Response(200)

    transport = kcc._KeyedTransport(SECRET, httpx.MockTransport(inner))
    with httpx.Client(transport=transport, timeout=7.0) as client:
        client.get("https://elsewhere.gov.in/page")
        response = client.get(f"{kcc.API_URL}?format=json")
    assert "api-key" not in seen[0].url.params
    assert seen[1].url.params["api-key"] == SECRET
    assert seen[1].extensions["timeout"]["read"] == 7.0
    assert "api-key" not in response.url.params


def test_robots_are_checked_before_the_api_is_called(tmp_path, monkeypatch):
    monkeypatch.setenv(kcc.API_KEY_ENV, SECRET)
    seen: list[httpx.URL] = []
    adapter = adapter_with(tmp_path, api_handler(1, seen))
    forbidden = robots_client(tmp_path, "User-agent: *\nDisallow: /\n")
    with forbidden as client, pytest.raises(PermissionError):
        list(adapter.collect(client))
    assert seen == []


def test_a_missing_key_fails_before_any_request(tmp_path, monkeypatch):
    monkeypatch.delenv(kcc.API_KEY_ENV, raising=False)
    seen: list[httpx.URL] = []
    adapter = adapter_with(tmp_path, api_handler(1, seen))
    with robots_client(tmp_path) as client, pytest.raises(KeyError):
        list(adapter.collect(client))
    assert seen == []


def test_the_adapter_is_dormant_and_uses_the_official_api_only():
    adapter = kcc.ADAPTER
    assert isinstance(adapter, SourceAdapter)
    assert adapter.enabled_by_default is False
    assert adapter.requires_env == ("DATA_GOV_IN_API_KEY",)
    assert kcc.API_HOST == "api.data.gov.in"


def test_the_source_record_is_the_godl_grant():
    source = kcc.ADAPTER.source
    assert (source.source_id, source.domain) == ("kcc", "agriculture")
    assert source.license_class == "explicit-open-licence"
    assert "worldwide, royalty-free, non-exclusive license" in source.license_quote
    provider = "Ministry of Agriculture and Farmers Welfare"
    assert source.publisher.startswith(provider)
    assert source.attribution.startswith(provider)
    assert "Published under Government Open Data License - India" in source.attribution
    assert kcc.LICENSE_URL in source.attribution
