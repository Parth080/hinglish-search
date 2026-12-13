"""Income Tax adapter tests, run on trimmed copies of real portal pages.

The fixtures are excerpts from the Income Tax Department's e-Filing portal, Ministry of
Finance, Government of India. They keep the portal's own markup, and each is wrapped in
a navigation menu and a footer, so a passing test proves the parser reads the content
and nothing around it.
"""

import re
from pathlib import Path

import httpx
import pytest
from bs4 import BeautifulSoup

from hinglish_search.corpus import build
from hinglish_search.corpus.fetch import FetchError, Page, PoliteClient
from hinglish_search.corpus.sources import SourceAdapter
from hinglish_search.corpus.sources.incometax import (
    ADAPTER,
    FAQ_PAGES,
    LICENSE_QUOTE,
    MANUAL_PAGES,
    MAX_PASSAGE_CHARS,
    PORTAL,
    SITEMAP_URL,
    Block,
    Passage,
    page_slug,
    pair_positions,
    parse_manual,
    parse_page,
    select_pages,
    sitemap_paths,
)
from hinglish_search.text import has_devanagari

FIXTURES = Path(__file__).parent / "fixtures" / "incometax"

REFUND = "help/refund_status_user_manual"
VERIFY_PAN = "help/e-filing-verify-pan-faq"
PROFILE = "help/how-to-use-my-e-filing-profile-faq"
DISCARD = "help/discard-return/faqs"
EPAY = "help/e-PayTax-faqs"
EVC_MANUAL = "help/how-to-generate-e-filing-evc"
NOTICE_MANUAL = "help/how-to-authenticate-notice"
CHANGE_PASSWORD = "help/all-topics/e-filing-services/managing-your-account/change-your-password/faq"
WRONG_HREFLANG = "hi/help/income-tax-form-upload"

# What the fake portal serves. Every page here is listed in the sitemap fixture, or is
# the wrong hreflang target that the adapter must never follow.
SITE = {
    "sitemap.xml": "sitemap.xml",
    REFUND: "refund_manual.html",
    VERIFY_PAN: "verify_pan_faq_en.html",
    f"hi/{VERIFY_PAN}": "verify_pan_faq_hi.html",
    PROFILE: "profile_faq_en.html",
    f"hi/{PROFILE}": "profile_faq_hi.html",
    DISCARD: "discard_return_faq.html",
    f"hi/{DISCARD}": "discard_return_faq.html",  # an English page at the Hindi address
    EPAY: "epay_faq.html",
    EVC_MANUAL: "evc_manual_en.html",
    f"hi/{EVC_MANUAL}": "evc_manual_hi.html",
    NOTICE_MANUAL: "authenticate_manual_en.html",
    f"hi/{NOTICE_MANUAL}": "authenticate_manual_hi.html",
    CHANGE_PASSWORD: "placeholder_en.html",
    f"hi/{CHANGE_PASSWORD}": "change_password_faq_hi.html",
    WRONG_HREFLANG: "verify_pan_faq_hi.html",
    "e-pay-tax-faq": "verify_pan_faq_en.html",
    "help/register-for-efiling-ca-faq": "verify_pan_faq_en.html",
    "help/all-topics/statutory-forms/popular-form/form24q-faq": "verify_pan_faq_en.html",
    "help/taxpayer-ledger-faq": "placeholder_en.html",
    "help/testpage-faq": "placeholder_en.html",
    "help/PrimaFacieAdjustment%28PFA%29andDefectiveNotice/faqs": "pdf_only.html",
    "help/company/return-applicable": "verify_pan_faq_en.html",
}


def read(name):
    return (FIXTURES / name).read_text(encoding="utf-8")


def faq(name):
    return parse_page(read(name), "faq")


def manual(name):
    return parse_page(read(name), "manual")


def page(body, title="Refund Guide | Income Tax Department"):
    return (
        f"<html><head><title>{title}</title></head><body><div class='itd_print_block_data'>"
        f"<div class='field--name-body'>{body}</div></div></body></html>"
    )


def first_lines(passages):
    return [passage.text.split("\n")[0] for passage in passages]


class FakePortal:
    """Serves the fixtures, and remembers every address that was asked for."""

    def __init__(self, robots=None):
        self.requested = []
        self.robots = robots

    def __call__(self, request):
        url = str(request.url)
        self.requested.append(url)
        if url.endswith("/robots.txt"):
            if self.robots is None:
                return httpx.Response(404)
            return httpx.Response(200, text=self.robots, headers={"content-type": "text/plain"})
        name = SITE.get(url.removeprefix(PORTAL))
        if name is None:
            return httpx.Response(404, text="<html><title>404 page</title></html>")
        return httpx.Response(
            200, content=read(name).encode(), headers={"content-type": "text/html"}
        )

    def was_asked_for(self, path):
        return f"{PORTAL}{path}" in self.requested


def collect(portal, cache_dir):
    client = PoliteClient(
        cache_dir=cache_dir,
        delay_seconds=0,
        transport=httpx.MockTransport(portal),
        sleep=lambda _: None,
    )
    with client:
        return list(ADAPTER.collect(client))


@pytest.fixture(scope="module")
def portal():
    return FakePortal()


@pytest.fixture(scope="module")
def docs(portal, tmp_path_factory):
    return collect(portal, tmp_path_factory.mktemp("cache"))


def docs_of(docs, slug, lang=None):
    found = [doc for doc in docs if doc.doc_id.split(":")[2] == slug]
    return [doc for doc in found if lang is None or doc.lang == lang]


# The licence record


def test_source_record_says_what_this_source_is():
    source = ADAPTER.source
    assert isinstance(ADAPTER, SourceAdapter)
    assert (source.source_id, source.domain) == ("incometax", "tax")
    assert source.license_class == "reproduce-with-attribution"
    assert source.languages == ["en", "hi"]
    assert ADAPTER.enabled_by_default
    assert ADAPTER.requires_env == ()


def test_licence_quote_is_verbatim_from_the_policy_page():
    assert LICENSE_QUOTE in read("website_policies.html")


def test_attribution_names_the_source_and_the_linking_restriction():
    attribution = ADAPTER.source.attribution
    assert "restricts linking to this Portal" in read("website_policies.html")
    assert "Income Tax Department" in attribution
    assert "restricts linking" in attribution
    assert "not linked" in attribution


# Which pages are collected


@pytest.mark.parametrize(
    "path",
    [
        "e-pay-tax-faq",  # an older copy of help/e-PayTax-faqs
        "help/e-filing-itr2-form-faq",  # an older copy of help/FileITR-2Online-FAQ
        "help/how-to-file-itr2-form",
        "help/register-for-efiling-ca-faq",
        "help/work-with-ca-faq",
        "help/MyCAFAQ",
        "help/manage-itdrein-faq",
        "formsfaqs",
        "help/statutory-forms/popular-form/form15cb-faq",
        "help/all-topics/statutory-forms/popular-form/form24q-faq",
        "help/taxpayer-ledger-faq",
        "help/testpage-faq",
        "help/challan-status-inquiry-faqs",
        "help/PrimaFacieAdjustment%28PFA%29andDefectiveNotice/faqs",
    ],
)
def test_page_is_left_out_of_the_allow_list(path):
    assert path not in FAQ_PAGES + MANUAL_PAGES


def test_no_allowed_page_is_for_intermediaries_or_statutory_forms():
    pattern = r"statutory|/form|[/-](ca|eri)([/-]|$)|itdrein|agency|deductor"
    found = [path for path in FAQ_PAGES + MANUAL_PAGES if re.search(pattern, path, re.IGNORECASE)]
    assert found == []


def test_the_flagship_manual_is_allowed():
    assert REFUND in MANUAL_PAGES


def test_every_allowed_page_has_its_own_slug():
    paths = FAQ_PAGES + MANUAL_PAGES
    assert len({page_slug(path) for path in paths}) == len(paths)


@pytest.mark.parametrize(
    ("path", "slug"),
    [
        (REFUND, "refund_status_user_manual"),
        (DISCARD, "discard-return-faqs"),
        (CHANGE_PASSWORD, "change-your-password-faq"),
        ("help/Payment%20of%20Demand%20without%20DRN", "payment-of-demand-without-drn"),
    ],
)
def test_page_slug(path, slug):
    assert page_slug(path) == slug


def test_sitemap_paths_are_relative_to_the_portal_and_skip_broken_entries():
    paths = sitemap_paths(read("sitemap.xml"))
    assert REFUND in paths
    assert not any("foportal" in path for path in paths)


def test_a_page_must_be_both_allowed_and_listed():
    listed = {VERIFY_PAN, REFUND, "help/register-for-efiling-ca-faq"}
    chosen = [(spec.path, spec.kind) for spec in select_pages(listed)]
    assert chosen == [(VERIFY_PAN, "faq"), (REFUND, "manual")]


# FAQ layouts. The portal has no single format.

DISCARD_FIRST_QUESTION = (
    "I filed my Original ITR u/s 139(1) on 30th July 2023 but not yet verified. Can I Discard it?"
)


@pytest.mark.parametrize(
    ("name", "count", "first_question", "answer_opening"),
    [
        ("verify_pan_faq_en.html", 5, "Why do I need to verify my PAN?", "You can verify"),
        ("verify_pan_faq_hi.html", 5, "मुझे अपना पैन सत्यापित करने की आवश्यकता क्यों है?", "आप अपना पैन"),
        (
            "discard_return_faq.html",
            8,
            DISCARD_FIRST_QUESTION,
            "Yes, user can avail",
        ),
        (
            "rectification_faq_en.html",
            3,
            "When do I need to submit a rectification request?",
            "A request for rectification",
        ),
        ("rectification_faq_hi.html", 3, "मुझे संशोधन अनुरोध कब जमा करने की आवश्यकता है?", "यदि रिकॉर्ड से"),
        ("ais_faq_en.html", 2, "What is Annual Information Statement (AIS)?", "Annual Information"),
        ("ais_faq_hi.html", 2, "वार्षिक सूचना विवरण (ए.आई.एस.) क्या है?", "वार्षिक सूचना विवरण"),
        (
            "new_tax_regime_faq.html",
            14,
            "What is the difference between the old and new tax regime?",
            "The tax slabs",
        ),
        (
            "grievances_faq.html",
            4,
            "Can I raise the grievance if I am not registered on e-filing portal?",
            "Yes, you can file",
        ),
        (
            "comply_notice_faq_hi.html",
            10,
            "''नोटिस का अनुपालन करें'' सुविधा का उपयोग क्\u200dया है?",
            '"नोटिस का अनुपालन"',
        ),
        (
            "link_aadhaar_faq_hi.html",
            2,
            "आधार और पैन लिंक करने की आवश्यकता किसे होती है?",
            "आयकर अधिनियम",
        ),
    ],
)
def test_faq_layout(name, count, first_question, answer_opening):
    passages = faq(name)
    assert len(passages) == count
    assert passages[0].title == first_question
    assert passages[0].text.startswith(answer_opening)


FAQ_FIXTURES = (
    "verify_pan_faq_en.html",
    "verify_pan_faq_hi.html",
    "profile_faq_hi.html",
    "discard_return_faq.html",
    "rectification_faq_hi.html",
    "ais_faq_en.html",
    "new_tax_regime_faq.html",
    "grievances_faq.html",
    "comply_notice_faq_hi.html",
    "epay_faq.html",
)


@pytest.mark.parametrize("name", FAQ_FIXTURES)
def test_answers_are_verbatim_from_the_page(name):
    source = "".join(BeautifulSoup(read(name), "lxml").get_text().split())
    for passage in faq(name):
        for line in passage.text.split("\n"):
            for cell in line.split(" | "):
                assert "".join(cell.split()) in source


QUESTION_MARKER = r"^(\d{1,3}\s*[.):]|q\s*[-.:;\d]|question\s*\d|प्र[.\d]|प्रश्न[-\s:\d])"
ANSWER_LABEL = r"^(ans\b|answer\s*:|resolution|response\s*:|उत्तर\s*:|समाधान|प्रतिक्रिया\s*:)"


@pytest.mark.parametrize("name", FAQ_FIXTURES)
def test_no_question_keeps_its_marker_and_no_answer_its_label(name):
    for passage in faq(name):
        assert not re.match(QUESTION_MARKER, passage.title, re.IGNORECASE), passage.title
        assert not re.match(ANSWER_LABEL, passage.text, re.IGNORECASE), passage.text


@pytest.mark.parametrize("name", FAQ_FIXTURES)
def test_nothing_from_around_the_content_gets_in(name):
    for passage in faq(name):
        document = f"{passage.title}\n{passage.text}"
        for noise in ("Skip to main content", "Follow us on", "Copyright @", "Home\n", "Glossary"):
            assert noise not in document


def test_an_answer_runs_all_the_way_to_the_next_question():
    first, second = faq("discard_return_faq.html")[:2]
    assert first.text.endswith("previously filed return.")
    assert second.text.startswith("No, if ITR is Discarded once")


def test_a_question_wrapped_over_two_bold_lines_is_one_question():
    assert faq("discard_return_faq.html")[4].title == (
        "I sent my ITR V to CPC and it is in transit and not yet reached CPC. But I don’t want "
        "to verify the ITR as I get to know that details not reported correctly. Can I still "
        "avail “Discard” option?"
    )


def test_questions_laid_out_in_a_table_are_found():
    questions = [passage.title for passage in faq("epay_faq.html")]
    assert "Draft Status of Challan?" in questions
    assert "“Paid” Status of Challan (CRN)?" in questions
    assert (
        "The status “Payment Not Initiated” displayed in the “Generated Challans” tab of the "
        "Challan (CRN)?"
    ) in questions


def test_a_section_may_restart_the_question_numbers():
    last = faq("epay_faq.html")[-1]
    assert last.title.startswith("What should I do if I experience a problem")


def test_a_section_title_between_questions_belongs_to_no_answer():
    paid = next(item for item in faq("epay_faq.html") if item.title.startswith("“Paid”"))
    assert "Net Banking" not in paid.text


def test_a_table_inside_an_answer_stays_in_that_answer():
    banks = faq("epay_faq.html")[1]
    assert "Banks available at e-Filing Portal\nAxis Bank Bandhan Bank" in banks.text


def test_only_the_closing_disclaimer_ends_a_page():
    passages = faq("epay_faq.html")
    assert "Disclaimer: The list of Authorized Banks is updated" in passages[1].text
    assert "legal advice" not in passages[-1].text


def test_a_closing_disclaimer_written_with_joiners_is_dropped():
    assert "कानूनी सलाह" not in faq("comply_notice_faq_hi.html")[-1].text


def test_a_glossary_after_the_last_answer_is_dropped():
    assert faq("grievances_faq.html")[-1].text == "No. You don’t need to e-verify"


def test_a_label_written_against_the_answer_is_removed():
    html = page(
        "<p><strong>1. आधार क्या है?</strong></p><p><b>उत्तर</b>आधार एक संख्या है।</p>"
        "<p><strong>2. पैन क्या है?</strong></p><p><b>उत्तर</b> पैन एक संख्या है।</p>"
    )
    assert [item.text for item in parse_page(html, "faq")] == ["आधार एक संख्या है।", "पैन एक संख्या है।"]


def test_an_answer_that_only_starts_like_a_label_is_kept():
    html = page(
        "<p><strong>1. What is it?</strong></p><p>Response to a notice is due in 15 days.</p>"
        "<p><strong>2. Who sees it?</strong></p><p>Answer the portal prompts to continue.</p>"
    )
    assert [item.text for item in parse_page(html, "faq")] == [
        "Response to a notice is due in 15 days.",
        "Answer the portal prompts to continue.",
    ]


def test_a_list_inside_an_answer_is_not_a_question():
    html = page(
        "<p><strong>1. How do I reset it?</strong></p><p>Follow these steps:</p>"
        "<p>1. Open the portal</p><p>2. Click Forgot Password</p>"
        "<p><strong>7. Net Banking</strong></p><p>Use your bank login.</p>"
        "<p><strong>2. Can I use Aadhaar?</strong></p><p>Yes, with an OTP.</p>"
    )
    first, second = parse_page(html, "faq")
    assert (first.title, second.title) == ("How do I reset it?", "Can I use Aadhaar?")
    assert first.text.endswith("Use your bank login.")
    assert "2. Click Forgot Password" in first.text


def test_a_question_sharing_a_line_with_its_answer_is_split():
    html = page(
        "<p><strong>1. पूँजी आस्ति का क्या अर्थ है? </strong>पूँजी आस्ति धारा 2(14) में है।</p>"
        "<p><strong>2. हस्तांतरण क्या है?</strong></p><p>आम तौर पर बेचना।</p>"
    )
    first, second = parse_page(html, "faq")
    assert (first.title, first.text) == ("पूँजी आस्ति का क्या अर्थ है?", "पूँजी आस्ति धारा 2(14) में है।")
    assert second.title == "हस्तांतरण क्या है?"


def test_a_short_bold_answer_survives():
    html = page(
        "<p><strong>1. Is it free?</strong></p><p><strong>No</strong></p>"
        "<p><strong>2. Is it online?</strong></p><p>Yes, it is.</p>"
        "<p><strong>Keep your receipt.</strong></p>"
        "<p><strong>3. Is it fast?</strong></p><p>Yes.</p>"
    )
    answers = [item.text for item in parse_page(html, "faq")]
    assert answers == ["No", "Yes, it is.\nKeep your receipt.", "Yes."]


def test_a_question_with_no_answer_keeps_its_place():
    html = page(
        "<p><strong>1. One?</strong></p><p>First answer.</p>"
        "<p><strong>2. Two?</strong></p>"
        "<p><strong>3. Three?</strong></p><p>Third answer.</p>"
    )
    assert [item.section for item in parse_page(html, "faq")] == [0, 2]


# Pages with nothing to offer


def test_a_placeholder_page_gives_nothing():
    assert faq("placeholder_en.html") == []
    assert manual("placeholder_en.html") == []


def test_a_pdf_only_page_gives_nothing():
    assert "PFA_Defective _FAQs _AY 24-25.pdf" in read("pdf_only.html")
    assert manual("pdf_only.html") == []


def test_an_embedded_pdf_widget_is_not_content():
    assert "FAQ on e-PAN.pdf" in read("instant_epan_faq.html")
    passages = faq("instant_epan_faq.html")
    assert len(passages) == 3
    assert not any("e-PAN.pdf" in item.text or "Document" in item.text for item in passages)


# Manuals


def test_the_refund_manual_says_when_a_refund_arrives():
    overview = manual("refund_manual.html")[0]
    assert overview.title == "Refund Status User Manual"
    assert overview.text.startswith("1. Overview\nIncome tax refund means")
    assert (
        "Usually, it takes 4-5 weeks for the refund to be credited to the account of the taxpayer."
    ) in overview.text


def test_a_manual_splits_at_its_headings():
    assert first_lines(manual("refund_manual.html")) == [
        "1. Overview",
        "2. Pre-requisites for availing this service",
        "3.1 Refund Status",
    ]


def test_a_steps_section_keeps_all_its_steps():
    steps = manual("refund_manual.html")[2].text
    assert "Step 1: Go to the e-Filing portal homepage." in steps
    assert steps.endswith("4. If the account that you have mentioned in the ITR has been closed.")


def test_image_placeholders_are_not_text():
    assert "Data responsive" in read("refund_manual.html")
    assert not any("Data responsive" in item.text for item in manual("refund_manual.html"))


@pytest.mark.parametrize("name", ["evc_manual_en.html", "evc_manual_hi.html"])
def test_related_topics_are_dropped(name):
    assert re.search("Related Topics|संबंधित विषय|सम्बंधित विषय", read(name))
    assert not any(re.search("Related Topics|संबंधित विषय", item.text) for item in manual(name))


def test_section_pointers_go_and_their_labels_stay():
    english, hindi = manual("evc_manual_en.html"), manual("evc_manual_hi.html")
    assert "Refer to Section" in read("evc_manual_en.html")
    assert "methods:\nNet Banking\nBank Account\nDemat Account" in english[2].text
    assert not any("Refer to" in item.text for item in english)
    assert "नेट बैंकिंग\nबैंक खाता\nडीमैट खाता\nबैंक ATM" in hindi[2].text
    assert not any("का संदर्भ लें" in item.text for item in hindi)


def test_a_table_row_keeps_each_label_beside_its_value():
    text = manual("bank_account_manual_en.html")[1].text
    assert "Service | Prerequisites\nAdd and Validate a Bank Account | 1. Account must be" in text


def test_a_long_section_splits_and_each_part_opens_with_its_heading():
    parts = [item for item in manual("grievances_manual.html") if item.section == 2]
    heading = "3. Departments to whom Grievances can be raised on e-Nivaran"
    assert len(parts) == 2
    assert all(item.text.startswith(f"{heading}\n") for item in parts)
    assert all(len(item.text) <= MAX_PASSAGE_CHARS + len(heading) + 1 for item in parts)


def test_a_split_part_records_the_line_it_starts_on():
    parts = [item for item in manual("grievances_manual.html") if item.section == 2]
    assert [item.first_line for item in parts] == [0, 9]


def test_a_label_stays_with_its_table_in_real_pages():
    passages = manual("grievances_manual.html")
    for label in ("Categories in e-filing Department:", "Categories in CPC-TDS Department:"):
        text = next(item.text for item in passages if label in item.text)
        following = text.split(f"{label}\n")[1]
        assert " | " in following.split("\n")[0]


def test_a_section_never_breaks_between_a_label_and_what_it_labels():
    filler = Block("x" * (MAX_PASSAGE_CHARS - 20))
    label = Block("Documents required:")
    table = Block("Form 16 | From your employer\nForm 26AS | From the portal", table=True)
    blocks = [Block("1. Overview", bold=True, lead="1. Overview"), filler, label, table]
    passages = parse_manual(blocks, "Refund Guide")
    assert len(passages) == 1
    assert passages[0].text.endswith("Documents required:\n" + table.text)


def test_a_manual_page_title_is_the_title_of_every_passage():
    assert {item.title for item in manual("evc_manual_en.html")} == {"Generate EVC User Manual"}


def test_a_hindi_heading_ending_in_a_danda_opens_a_section():
    assert manual("authenticate_manual_hi.html")[1].text.startswith("2। इस सेवा का लाभ")


def test_a_label_in_a_heading_tag_does_not_open_a_section():
    html = page(
        "<h2>1. Overview</h2><p>First paragraph.</p><h4>Note:</h4><p>Keep your receipt.</p>"
        "<h2>2. Steps</h2><p>Go to the portal.</p>"
    )
    assert first_lines(parse_page(html, "manual")) == ["1. Overview", "2. Steps"]


def test_a_long_numbered_subsection_still_opens_a_section():
    heading = "3.4. To view and submit a response " + "to a notice from an officer " * 6
    html = page(
        f"<p><strong>3. Steps</strong></p><p>Log in first.</p>"
        f"<p><strong>{heading}</strong></p><p>Open the notice.</p>"
    )
    passages = parse_page(html, "manual")
    assert len(passages) == 2
    assert passages[1].text.endswith("Open the notice.")


def test_a_numbered_sentence_is_not_a_heading():
    html = page(
        "<p><strong>1. Overview</strong></p><p>Before you start:</p>"
        "<p><strong>2. Click the link on the page.</strong></p><p>Then wait.</p>"
    )
    assert first_lines(parse_page(html, "manual")) == ["1. Overview"]


def test_a_manual_with_no_numbers_uses_its_heading_tags():
    assert first_lines(manual("calculator_manual.html"))[:3] == [
        "Overview",
        "Prerequisites to Avail This Service",
        "Step-by-Step Guide",
    ]


def test_a_title_before_the_first_heading_is_not_a_passage():
    html = page(
        "<p>Refund Guide</p><h2>Refund Guide &gt; User Manual</h2>"
        "<p><strong>1. Overview</strong></p><p>The service is free for every taxpayer.</p>"
    )
    passages = parse_page(html, "manual")
    assert [item.text for item in passages] == [
        "1. Overview\nThe service is free for every taxpayer."
    ]


# Pairing


def test_pages_with_the_same_questions_pair_by_position():
    english, hindi = faq("verify_pan_faq_en.html"), faq("verify_pan_faq_hi.html")
    assert pair_positions(english, hindi) == [(index, index) for index in range(5)]


def test_pages_with_different_questions_do_not_pair_even_where_they_overlap():
    assert pair_positions(faq("profile_faq_en.html"), faq("profile_faq_hi.html")) == []


def test_a_manual_with_the_same_sections_pairs():
    english, hindi = manual("authenticate_manual_en.html"), manual("authenticate_manual_hi.html")
    assert pair_positions(english, hindi) == [(index, index) for index in range(5)]


def test_a_manual_with_extra_sections_does_not_pair():
    assert pair_positions(manual("evc_manual_en.html"), manual("evc_manual_hi.html")) == []


def test_a_section_pairs_only_if_its_parts_begin_on_the_same_lines():
    english = [
        Passage("t", "a", 0),
        Passage("t", "b", 1, 0),
        Passage("t", "c", 1, 7),
        Passage("t", "d", 2, 0),
        Passage("t", "e", 2, 9),
    ]
    hindi = [
        Passage("t", "a", 0),
        Passage("t", "b", 1, 0),
        Passage("t", "c", 1, 5),
        Passage("t", "d", 2, 0),
        Passage("t", "e", 2, 9),
    ]
    assert pair_positions(english, hindi) == [(0, 0), (3, 3), (4, 4)]


def test_a_blank_answer_in_one_language_stops_pairing_rather_than_shifting_it():
    english = [Passage("t", "a", 0), Passage("t", "c", 2)]
    hindi = [Passage("t", "a", 0), Passage("t", "b", 1)]
    assert pair_positions(english, hindi) == []


# The whole adapter, against a fake portal


def test_the_flagship_document_is_collected(docs):
    found = [doc for doc in docs if "Usually, it takes 4-5 weeks" in doc.text]
    assert len(found) == 1
    doc = found[0]
    assert (doc.source_id, doc.domain, doc.lang) == ("incometax", "tax", "en")
    assert doc.title == "Refund Status User Manual"
    assert doc.url == f"{PORTAL}{REFUND}"
    assert doc.pair_key is None
    assert not doc.adapted


def test_the_sitemaps_wrong_hreflang_is_never_followed(portal, docs):
    assert WRONG_HREFLANG in read("sitemap.xml")
    assert portal.was_asked_for(f"hi/{REFUND}")
    assert not portal.was_asked_for(WRONG_HREFLANG)
    assert docs_of(docs, "refund_status_user_manual", "hi") == []


@pytest.mark.parametrize(
    "path",
    [
        "e-pay-tax-faq",
        "help/register-for-efiling-ca-faq",
        "help/all-topics/statutory-forms/popular-form/form24q-faq",
        "help/taxpayer-ledger-faq",
        "help/testpage-faq",
        "help/PrimaFacieAdjustment%28PFA%29andDefectiveNotice/faqs",
        "help/company/return-applicable",
    ],
)
def test_a_listed_page_outside_the_allow_list_is_never_fetched(portal, docs, path):
    assert path in sitemap_paths(read("sitemap.xml"))
    assert not portal.was_asked_for(path)


def test_every_document_on_a_page_has_the_same_url(docs):
    for slug in ("e-filing-verify-pan-faq", EVC_MANUAL.removeprefix("help/")):
        for lang in ("en", "hi"):
            assert len({doc.url for doc in docs_of(docs, slug, lang)}) == 1


def test_document_ids_are_unique(docs):
    assert len({doc.doc_id for doc in docs}) == len(docs)


def test_paired_pages_share_keys_and_keep_their_own_urls(docs):
    english = docs_of(docs, "e-filing-verify-pan-faq", "en")
    hindi = docs_of(docs, "e-filing-verify-pan-faq", "hi")
    expected = [f"incometax:e-filing-verify-pan-faq:{index}" for index in range(5)]
    assert [doc.pair_key for doc in english] == expected
    assert [doc.pair_key for doc in hindi] == expected
    assert {doc.url for doc in english} == {f"{PORTAL}{VERIFY_PAN}"}
    assert {doc.url for doc in hindi} == {f"{PORTAL}hi/{VERIFY_PAN}"}


def test_an_unequal_hindi_page_stays_unpaired_and_shares_the_english_url(docs):
    english = docs_of(docs, page_slug(PROFILE), "en")
    hindi = docs_of(docs, page_slug(PROFILE), "hi")
    assert (len(english), len(hindi)) == (7, 8)
    assert all(doc.pair_key is None for doc in english + hindi)
    assert {doc.url for doc in english + hindi} == {f"{PORTAL}{PROFILE}"}


def test_a_hindi_page_behind_an_english_placeholder_is_kept(docs):
    slug = page_slug(CHANGE_PASSWORD)
    assert docs_of(docs, slug, "en") == []
    hindi = docs_of(docs, slug, "hi")
    assert len(hindi) == 6
    assert {doc.url for doc in hindi} == {f"{PORTAL}hi/{CHANGE_PASSWORD}"}


def test_english_text_at_the_hindi_address_is_not_hindi(docs):
    assert len(docs_of(docs, page_slug(DISCARD), "en")) == 8
    assert docs_of(docs, page_slug(DISCARD), "hi") == []


def test_every_hindi_document_is_in_hindi(docs):
    assert all(has_devanagari(doc.text) for doc in docs if doc.lang == "hi")
    assert not any(has_devanagari(doc.text) for doc in docs if doc.lang == "en")


def test_robots_rules_are_respected(tmp_path):
    portal = FakePortal(robots=f"User-agent: *\nDisallow: /iec/foportal/{VERIFY_PAN}\n")
    found = collect(portal, tmp_path / "cache")
    assert not portal.was_asked_for(VERIFY_PAN)
    assert portal.was_asked_for(f"hi/{VERIFY_PAN}")
    assert docs_of(found, "e-filing-verify-pan-faq", "en") == []
    assert len(docs_of(found, "refund_status_user_manual")) == 3


def test_retrieved_on_is_the_date_the_page_was_fetched():
    class FixedDateClient:
        def robots_allows(self, url):
            return True

        def get(self, url):
            name = SITE.get(url.removeprefix(PORTAL))
            status = 200 if name else 404
            content = read(name).encode() if name else b""
            return Page(url, status, content, "text/html", "2026-10-31T23:59:59Z", True)

    found = list(ADAPTER.collect(FixedDateClient()))
    assert found
    assert {doc.retrieved_on for doc in found} == {"2026-10-31"}


def test_a_failed_page_is_not_silently_treated_as_an_empty_one(tmp_path):
    def handler(request):
        if str(request.url) == SITEMAP_URL:
            return httpx.Response(200, text=read("sitemap.xml"))
        return httpx.Response(500)

    client = PoliteClient(
        cache_dir=tmp_path / "cache",
        delay_seconds=0,
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    with client, pytest.raises(FetchError):
        list(ADAPTER.collect(client))


# What the corpus build then does with these documents


def test_no_language_version_of_a_page_can_cross_the_split(docs):
    cleaned, _ = build.drop_unusable(docs)
    grouped = build.assign_groups(cleaned)
    components = build.split_components(grouped)
    for slug in (page_slug(PROFILE), page_slug(EVC_MANUAL), "e-filing-verify-pan-faq"):
        members = docs_of(grouped, slug)
        assert {doc.lang for doc in members} == {"en", "hi"}
        assert len({components[doc.doc_id] for doc in members}) == 1


def test_shared_manual_headings_do_not_link_unrelated_manuals(docs):
    """Most manuals share "Prerequisites..." headings. Titles must not carry them."""
    cleaned, _ = build.drop_unusable(docs)
    links = build.find_links(cleaned)
    by_id = {doc.doc_id: doc for doc in cleaned}
    crossing = [
        (first, second)
        for first, second in links
        if by_id[first].doc_id.split(":")[2] != by_id[second].doc_id.split(":")[2]
    ]
    assert crossing == []
