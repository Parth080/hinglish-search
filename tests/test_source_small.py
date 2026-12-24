"""The three small source adapters: RBI FAME, DGCA Know Your Rights and CPGRAMS.

HTML tests read trimmed copies of the real pages. FAME tests read the saved text
positions of real pages, plus tiny PDFs built here, because RBI's PDF must not be
rehosted. Nothing here touches the network.
"""

import io
import json
from pathlib import Path

import pytest
from bs4 import BeautifulSoup
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from hinglish_search.corpus.build import split_components
from hinglish_search.corpus.fetch import FetchError, Page
from hinglish_search.corpus.sources import SourceAdapter, cpgrams, dgca, rbi_fame
from hinglish_search.corpus.sources._html import block_lines
from hinglish_search.corpus.sources.rbi_fame import Run, page_text

FIXTURES = Path(__file__).parent / "fixtures" / "small_sources"
FETCHED_AT = "2026-03-04T05:06:07Z"

CPGRAMS_HTML = (FIXTURES / "cpgrams_faq.html").read_text(encoding="utf-8")
DGCA_HTML = (FIXTURES / "dgca_kyr.html").read_text(encoding="utf-8")


class FakeClient:
    """Serves one saved response the way PoliteClient would."""

    def __init__(self, content: bytes, status: int = 200, allowed: bool = True) -> None:
        self.content = content
        self.status = status
        self.allowed = allowed
        self.fetched: list[str] = []

    def robots_allows(self, url: str) -> bool:
        return self.allowed

    def get(self, url: str) -> Page:
        self.fetched.append(url)
        return Page(url, self.status, self.content, "text/html", FETCHED_AT, False)


def passages() -> dict[str, dgca.Passage]:
    return {passage.slug: passage for passage in dgca.parse_passages(DGCA_HTML)}


def fame_page(number: int) -> list[Run]:
    data = json.loads((FIXTURES / "fame_runs.json").read_text(encoding="utf-8"))
    return [Run(*row) for row in data["pages"][str(number)]]


def text_line(text: str, y: float, x: float = 40.0) -> Run:
    return Run(x, y, "BentonSans-Regular", 10.0, text)


def heading(number: int, title: str) -> list[Run]:
    return [
        Run(44.0, 550.0, "BentonSans-Bold", 10.0, f"Message {number}"),
        Run(120.0, 549.0, "BentonSans-Black", 14.0, f" {title}"),
    ]


def small_booklet() -> dict[int, list[Run]]:
    """Two messages, the first over two pages, with the filler a real booklet has."""
    return {
        1: [],
        2: fame_page(2),
        3: [],
        4: [],
        5: [
            text_line("Message 1 - Budgets ..........01", 500.0),
            text_line("Message 2 -Credit ..........04", 480.0),
        ],
        6: [text_line("Financial Inclusion and Development Department, RBI", 300.0)],
        7: [*heading(1, "Budgets"), text_line("The first page of the message.", 400.0)],
        8: [text_line("The second page of the message.", 400.0)],
        9: [text_line("Financial Inclusion and Development Department, RBI", 300.0)],
        10: [*heading(2, "Credit"), text_line("All about credit.", 400.0)],
        11: [text_line("Notes", 500.0)],
        12: [text_line("Financial Inclusion and Development Department", 300.0)],
    }


def pdf_with(contents: dict[int, bytes]) -> bytes:
    """A real PDF whose pages draw the given content streams."""

    def font(name: str) -> DictionaryObject:
        return DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject(name),
                NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
            }
        )

    fonts = DictionaryObject(
        {
            NameObject("/F1"): font("/ABCDEF+BentonSans-Regular"),
            NameObject("/F2"): font("/ABCDEF+RupeeForadian"),
            NameObject("/F3"): font("/ABCDEF+Wingdings-Regular"),
            NameObject("/F4"): font("/Courier"),
        }
    )
    writer = PdfWriter()
    for number in range(1, max(contents) + 1):
        page = writer.add_blank_page(width=396, height=612)
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): fonts})
        stream = DecodedStreamObject()
        stream.set_data(contents.get(number, b""))
        page.replace_contents(stream)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def draw(text: str, y: int = 500, font: str = "F1", x: int = 40, size: int = 10) -> bytes:
    """Text drawn the way the booklet does: unit font size, scaled by the text matrix."""
    return f"BT /{font} 1 Tf {size} 0 0 {size} {x} {y} Tm ({text}) Tj ET\n".encode("latin-1")


def draw_heading(number: int, title: str) -> bytes:
    return draw(f"Message {number}", y=550) + draw(title, y=549, x=120, size=14)


def read_drawn(stream: bytes) -> list[Run]:
    reader = PdfReader(io.BytesIO(pdf_with({1: stream})))
    return rbi_fame.read_runs(reader.pages[0])


def tiny_booklet_pdf() -> bytes:
    return pdf_with(
        {
            2: draw(rbi_fame.GRANT) + draw(rbi_fame.EDITION, y=480),
            5: draw("Message 1 - Budgets ..........01")
            + draw("Message 2 - Credit ..........02", y=480),
            7: draw_heading(1, "Budgets") + draw("All about budgets."),
            8: draw_heading(2, "Credit") + draw("All about credit."),
        }
    )


# block_lines


def test_each_block_gets_a_line_and_spacers_vanish():
    html = "<div><p>One  two</p><p>&nbsp;</p><ul><li>Three</li><li>Four<br>Five</li></ul></div>"
    assert block_lines(BeautifulSoup(html, "lxml").div) == ["One two", "Three", "Four", "Five"]


def test_inline_tags_stay_on_their_line():
    html = "<p>Visit <a href='/x'>the site</a> <b>now</b>.</p>"
    assert block_lines(BeautifulSoup(html, "lxml").p) == ["Visit the site now."]


def test_loose_text_between_blocks_is_kept_and_comments_are_not():
    html = "<div><ul><li>Item</li></ul>Loose text<!-- hidden --></div>"
    assert block_lines(BeautifulSoup(html, "lxml").div) == ["Item", "Loose text"]


# Every adapter


@pytest.mark.parametrize(
    ("module", "source_id", "domain"),
    [
        (cpgrams, "cpgrams", "grievances"),
        (dgca, "dgca", "air_travel"),
        (rbi_fame, "rbi_fame", "banking"),
    ],
)
def test_each_module_defines_its_adapter(module, source_id, domain):
    assert isinstance(module.ADAPTER, SourceAdapter)
    assert module.ADAPTER.source.source_id == source_id
    assert module.ADAPTER.source.domain == domain
    assert module.ADAPTER.source.license_class == "reproduce-with-attribution"
    assert module.ADAPTER.enabled_by_default


ADAPTER_CLASSES = [cpgrams.CpgramsAdapter, dgca.DgcaAdapter, rbi_fame.RbiFameAdapter]


@pytest.mark.parametrize("adapter_class", ADAPTER_CLASSES)
def test_nothing_is_fetched_when_robots_forbids_it(adapter_class):
    client = FakeClient(b"", allowed=False)
    with pytest.raises(PermissionError, match="robots.txt"):
        list(adapter_class().collect(client))
    assert client.fetched == []


@pytest.mark.parametrize("adapter_class", ADAPTER_CLASSES)
def test_an_error_page_fails_instead_of_yielding_nothing(adapter_class):
    with pytest.raises(FetchError, match="HTTP 404"):
        list(adapter_class().collect(FakeClient(b"gone", status=404)))


@pytest.mark.parametrize(
    ("adapter_class", "content"),
    [
        (cpgrams.CpgramsAdapter, CPGRAMS_HTML.encode()),
        (dgca.DgcaAdapter, DGCA_HTML.encode()),
        (rbi_fame.RbiFameAdapter, tiny_booklet_pdf()),
    ],
)
def test_the_snapshot_date_comes_from_the_fetch(adapter_class, content):
    adapter = adapter_class()
    docs = list(adapter.collect(FakeClient(content)))
    assert docs
    assert {doc.retrieved_on for doc in docs} == {"2026-03-04"}
    assert adapter.source.retrieved_on == "2026-03-04"
    assert {doc.source_id for doc in docs} == {adapter.source.source_id}
    assert {doc.domain for doc in docs} == {adapter.source.domain}
    assert len({doc.doc_id for doc in docs}) == len(docs)
    assert not any(doc.adapted for doc in docs)


# CPGRAMS


def test_cpgrams_uses_the_bare_domain():
    assert cpgrams.FAQ_URL.startswith("https://pgportal.gov.in/")


def test_cpgrams_titles_drop_the_number_and_ids_keep_it():
    docs = list(cpgrams.CpgramsAdapter().collect(FakeClient(CPGRAMS_HTML.encode())))
    assert [doc.doc_id for doc in docs] == [
        "cpgrams-02",
        "cpgrams-03",
        "cpgrams-10",
        "cpgrams-16",
    ]
    assert docs[0].title == "Where can the grievances be sent?"


def test_cpgrams_all_questions_share_the_page_url():
    docs = cpgrams.CpgramsAdapter().collect(FakeClient(CPGRAMS_HTML.encode()))
    assert {doc.url for doc in docs} == {cpgrams.FAQ_URL}


def test_cpgrams_keeps_text_stranded_after_a_list():
    answer = {number: text for number, _, text in cpgrams.parse_faq(CPGRAMS_HTML)}[2]
    assert answer.splitlines() == [
        "The grievances can be sent to :",
        "The Department of Administrative Reforms and Public Grievances. (pgportal.gov.in)",
        "The Department of Pensions and Pensioners’ Welfare.(DP&PW) (pgportal.gov.in/pension/)",
        (
            "The above nodal agencies receive grievances online through pgportal.gov.in as well "
            "as by post or by hand in person, from the public."
        ),
    ]


def test_cpgrams_keeps_the_gaps_in_its_own_wording():
    answers = {number: text for number, _, text in cpgrams.parse_faq(CPGRAMS_HTML)}
    assert answers[3].startswith("The grievances can be lodged online on . In cases where")
    assert answers[16].startswith("1. The request for deactivation")


def test_cpgrams_leaves_out_the_page_around_the_questions():
    text = " ".join(
        f"{question} {answer}" for _, question, answer in cpgrams.parse_faq(CPGRAMS_HTML)
    )
    for chrome in ("Sign In", "Content owned", "Frequently Asked Questions"):
        assert chrome not in text


def test_cpgrams_page_without_questions_fails():
    with pytest.raises(ValueError, match="no questions"):
        cpgrams.parse_faq("<html><body><p>Service unavailable</p></body></html>")


def test_cpgrams_unnumbered_question_fails():
    html = (
        '<div id="accordion"><div class="card"><div class="card-header">Why?</div>'
        '<div class="card-body">Because.</div></div></div>'
    )
    with pytest.raises(ValueError, match="numbered question"):
        cpgrams.parse_faq(html)


# DGCA


def test_dgca_each_refund_time_stays_with_its_payment_method():
    assert passages()["refund"].text.splitlines()[:3] == [
        "Payment by Cash: Refund Processing Time Immediately",
        "Payment by Credit Card: Refund Processing Time Within 7 Days",
        "Payment through Travel Agent: Refund Processing Time Kindly approach your Travel Agent",
    ]


def test_dgca_other_tables_keep_cells_with_their_labels():
    assert passages()["delays"].text.splitlines()[:2] == [
        "Less than 24 Hrs: You are entitled for meals & refreshments at airport",
        "More than 24 Hrs: You are entitled for hotel accommodation with transfers",
    ]
    lines = passages()["denied-boarding"].text.splitlines()
    assert (
        "Against your wish: Airline is liable to pay you monetary compensation in accordance "
        "with the provisions of CAR, Section 3, Series M, Part IV."
    ) in lines


def test_dgca_icon_only_table_leaves_no_bare_labels():
    text = passages()["alcohol"].text
    assert "Domestic Flights" not in text
    assert "International Flights" not in text
    assert text.startswith("Caution while using alcohol on international flights")


def test_dgca_inner_sections_become_passages_of_their_own():
    assert list(passages()) == [
        "refund",
        "delays",
        "cancellation",
        "denied-boarding",
        "airfare-component",
        "alcohol",
    ]
    assert passages()["cancellation"].title == "Travel Issues: Cancellation"


def test_dgca_small_inner_lists_stay_inside_their_page():
    text = passages()["airfare-component"].text
    assert "Government\nService Tax\nOptional Services" in text


def test_dgca_navigation_is_left_out():
    for passage in passages().values():
        lines = passage.text.splitlines()
        assert "Back" not in lines
        assert not any(line.endswith("View") for line in lines)
        assert passage.title.split(": ")[-1] not in lines  # the page name is the title


def test_dgca_commented_out_markup_is_left_out():
    html = (
        '<div class="accordion_in"><div class="acc_head"><p class="left">Group</p></div>'
        '<div id="pageContent1-1"><div><p class="pName">Name</p></div>'
        "<p>Kept <!-- <a>hidden</a> --></p></div></div>"
    )
    assert dgca.parse_passages(html)[0].text == "Kept"


def test_dgca_unexpected_table_shape_fails():
    html = (
        '<div class="accordion_in"><div class="acc_head"><p class="left">Group</p></div>'
        '<div id="pageContent1-1"><div><p class="pName">Name</p></div>'
        '<table><tr><td class="a">One row only</td></tr></table></div></div>'
    )
    with pytest.raises(ValueError):
        dgca.parse_passages(html)


def test_dgca_page_without_sections_fails():
    with pytest.raises(ValueError, match="no sections"):
        dgca.parse_passages("<html><body><p>Request cannot be processed</p></body></html>")


def test_dgca_every_passage_lands_on_one_side_of_the_split():
    docs = list(dgca.DgcaAdapter().collect(FakeClient(DGCA_HTML.encode())))
    assert {doc.url for doc in docs} == {dgca.PAGE_URL}
    assert len(set(split_components(docs).values())) == 1


# FAME: reading the PDF


def test_a_tightening_kern_does_not_split_a_word():
    stream = b"BT /F1 1 Tf 10 0 0 10 40 500 Tm [(T) 127 (aking a passbook)] TJ ET"
    assert [run.text for run in read_drawn(stream)] == ["Taking a passbook"]


def test_a_real_gap_drawn_as_a_kern_stays_a_space():
    stream = b"BT /F1 1 Tf 10 0 0 10 40 500 Tm [(Bank) -700 (Note)] TJ ET"
    assert [run.text for run in read_drawn(stream)] == ["Bank Note"]


def test_the_rupee_font_draws_a_rupee_sign_for_a_backtick():
    assert read_drawn(draw("`", font="F2"))[0].text == "₹"


def test_a_backtick_in_ordinary_text_is_left_alone():
    assert read_drawn(draw("a ` b"))[0].text == "a ` b"


def test_dingbat_letters_become_bullets():
    run = read_drawn(draw("l", font="F3"))[0]
    assert run.text == "• "
    assert run.font == "Wingdings-Regular"


def test_runs_carry_their_position_and_font_size():
    run = read_drawn(draw("Hello", y=300))[0]
    assert (run.x, run.y, run.size, run.font) == (40.0, 300.0, 10.0, "BentonSans-Regular")


@pytest.mark.parametrize("y", [583, 19])
def test_running_headers_and_page_numbers_are_dropped(y):
    assert read_drawn(draw("FAME", y=y)) == []


def test_stray_courier_text_from_artwork_is_dropped():
    assert read_drawn(draw("pbk a", font="F4")) == []


# FAME: reading order


def test_a_label_stays_above_its_own_list():
    text = page_text(30, fame_page(30))
    positions = [
        text.index(part)
        for part in ("Dos\n", "Keep UPI App updated", "Don’ts\n", "Never share your PIN")
    ]
    assert positions == sorted(positions)


def test_frames_drawn_out_of_order_are_put_back():
    lines = page_text(10, fame_page(10)).splitlines()
    assert lines[0] == "Passive vs. Active Savings"
    assert lines[-1].startswith("In the event of death of the depositor")


def test_side_by_side_frames_read_left_to_right_and_do_not_mix():
    lines = page_text(10, fame_page(10)).splitlines()
    assert (
        "Money in regular Savings Bank accounts fetches very low rates of interest, hence can be "
        "termed passive savings."
    ) in lines
    assert (
        "Instead, invest in Recurring/Fixed Deposits of banks that fetch better returns." in lines
    )


def test_message_headings_leave_the_text():
    assert "Deposit Accounts" not in page_text(10, fame_page(10))


def test_wrapped_lines_join_and_bullets_stay_apart():
    lines = page_text(10, fame_page(10)).splitlines()
    assert "• Taking a passbook/statement of account & checking entries periodically" in lines
    assert "• Keeping cheque-book (if taken) in safe custody" in lines


def test_a_heading_stays_apart_from_its_body():
    lines = page_text(10, fame_page(10)).splitlines()
    position = lines.index("What is nomination and why nominate?")
    assert lines[position + 1].startswith("A nominee is the person")


def test_urls_broken_across_lines_are_rejoined():
    text = page_text(16, fame_page(16))
    assert "(https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=56498)." in text
    assert "(https://udgam.rbi.org.in/unclaimed-deposits/#/login)" in text


def test_a_line_that_wraps_keeps_its_trailing_space_and_joins():
    runs = [text_line("A line that wraps ", 300.0), text_line("Onto the next one.", 288.0)]
    assert page_text(1, runs) == "A line that wraps Onto the next one."


def test_a_line_that_ended_on_purpose_stays_apart():
    runs = [text_line("Principal ₹ 10,000", 300.0), text_line("Interest ₹ 1,000", 288.0)]
    assert page_text(1, runs) == "Principal ₹ 10,000\nInterest ₹ 1,000"


def test_a_hand_broken_line_joins_when_the_next_line_runs_on():
    assert "for ten years or more on their respective websites." in page_text(16, fame_page(16))


# FAME: tables


def test_remittance_cells_stay_with_their_channel_and_feature():
    lines = page_text(28, fame_page(28)).splitlines()
    assert (
        "Features: Minimum amount required | NEFT: No minimum amount | RTGS: ₹ 2 Lakhs "
        "| IMPS: No minimum amount"
    ) in lines
    assert (
        "Features: Maximum amount that can be transferred | NEFT: Any Amount | RTGS: Any Amount "
        "| IMPS: ₹ 5 lakhs"
    ) in lines


def test_a_header_row_names_columns_and_is_not_a_row_of_its_own():
    assert "Features: Features" not in page_text(28, fame_page(28))


def test_a_cell_wrapped_over_lines_reads_whole():
    text = page_text(28, fame_page(28))
    assert "IMPS: 24/7- Round the clock even on weekends and bank holidays" in text


def test_liability_limits_stay_with_their_account_types():
    lines = page_text(35, fame_page(35)).splitlines()
    assert "Type of Account: • BSBD Accounts | Maximum Liability: ₹5000/-" in lines
    assert (
        "Type of Account: • All other Current/Cash Credit/Overdraft Accounts • Credit cards with "
        "limit above Rs.5 lakh | Maximum Liability: ₹25000/-"
    ) in lines


def test_a_table_sits_where_it_was_printed():
    text = page_text(35, fame_page(35))
    assert text.index("whichever is lower.") < text.index("Type of Account") < text.index("BEWARE!")


def test_each_inflation_scenario_keeps_its_own_figures():
    text = page_text(21, fame_page(21))
    assert "SCENARIO 1: Money deposited at 6% per annum Return – 6% Inflation – 4%" in text
    assert "| SCENARIO 2: Money not deposited and held in cash Return – 0% Inflation – 4%" in text


# FAME: what the printed page says


def test_labels_that_need_their_ticks_and_crosses_are_left_out():
    text = page_text(9, fame_page(9))
    assert "For personal expenditure" not in text
    assert "irresponsibly" not in text
    assert "Examples of good borrowing are mortgage loans" in text


def test_formula_fragments_are_left_out():
    lines = page_text(18, fame_page(18)).splitlines()
    assert "P = principal; I = interest; r = rate of interest and n = no. of years" in lines
    assert not any("where10" in line or line in ("(", ")", "100") for line in lines)


def test_a_position_jump_gets_its_lost_space_back():
    assert "www.sachet.rbi.org.in to report" in page_text(38, fame_page(38))


@pytest.mark.parametrize(
    ("layer", "printed"),
    [
        ("money has a‘Time Value’.", "money has a ‘Time Value’."),
        ("Access infor Mation)", "Access inforMation)"),
        ("( www.udgam.rbi.org.in)", "(www.udgam.rbi.org.in)"),
    ],
)
def test_slips_in_the_text_layer_read_as_printed(layer, printed):
    assert page_text(1, [text_line(layer, 300.0)]) == printed


def test_white_spacer_text_is_not_printed():
    lines = page_text(44, fame_page(44)).splitlines()
    assert "When to approach the RBI Ombudsman?" in lines


# FAME: the booklet


def test_the_contents_page_lists_thirty_messages():
    entries = rbi_fame.contents(fame_page(5))
    assert [number for number, _, _ in entries] == list(range(1, 31))
    assert entries[10] == (11, "Diversification", 26)
    assert entries[22][1] == "Relief from Calamities / आपदा से राहत"
    assert entries[29] == (30, "UDGAM portal", 58)


def test_a_message_runs_to_the_next_one_and_skips_filler_pages():
    messages = rbi_fame.messages_from_runs(small_booklet())
    assert [(message.number, message.title) for message in messages] == [
        (1, "Budgets"),
        (2, "Credit"),
    ]
    assert messages[0].text == "The first page of the message.\nThe second page of the message."
    assert messages[1].text == "All about credit."


def test_a_contents_entry_with_no_message_behind_it_fails():
    pages = small_booklet()
    pages[10] = [text_line("All about credit.", 400.0)]
    with pytest.raises(ValueError, match="message 2 does not open"):
        rbi_fame.messages_from_runs(pages)


def test_empty_contents_page_fails():
    pages = small_booklet()
    pages[5] = [text_line("Table of Contents", 500.0)]
    with pytest.raises(ValueError, match="no messages"):
        rbi_fame.messages_from_runs(pages)


@pytest.mark.parametrize("wording", [rbi_fame.GRANT, rbi_fame.EDITION])
def test_a_booklet_without_the_grant_or_edition_is_refused(wording):
    pages = small_booklet()
    pages[2] = [run for run in pages[2] if run.text.strip() != wording]
    with pytest.raises(ValueError, match="not the expected booklet"):
        rbi_fame.messages_from_runs(pages)


def test_every_message_gets_its_own_url_so_it_can_split_alone():
    docs = list(rbi_fame.RbiFameAdapter().collect(FakeClient(tiny_booklet_pdf())))
    assert [doc.url for doc in docs] == [
        f"{rbi_fame.PDF_URL}#message-1",
        f"{rbi_fame.PDF_URL}#message-2",
    ]
    assert len(set(split_components(docs).values())) == 2


def test_documents_read_back_from_a_real_pdf():
    docs = list(rbi_fame.RbiFameAdapter().collect(FakeClient(tiny_booklet_pdf())))
    assert [(doc.doc_id, doc.title, doc.text) for doc in docs] == [
        ("rbi_fame-01", "Budgets", "All about budgets."),
        ("rbi_fame-02", "Credit", "All about credit."),
    ]


def test_the_attribution_names_the_booklet_and_links_nothing():
    source = rbi_fame.ADAPTER.source
    assert "Financial Awareness Messages (FAME), Fourth Edition" in source.attribution
    assert "Reserve Bank of India" in source.attribution
    assert "http" not in source.attribution
    assert source.license_quote == rbi_fame.GRANT
