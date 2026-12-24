import json
from collections import Counter
from pathlib import Path

import pytest

from hinglish_search.gen.prompts import (
    EXAMPLE_QUERIES,
    EXAMPLES,
    MAX_DOC_CHARS,
    PROMPT_VERSION,
    STYLES,
    QueryBatch,
    build_messages,
    example_for,
    prompt_fingerprint,
    total_queries,
)
from hinglish_search.hygiene import find_leaks
from hinglish_search.paths import ROOT, TESTSET_DIR
from hinglish_search.schema import QUERY_TAGS, Doc, Query, read_jsonl
from hinglish_search.text import has_devanagari

# The one hash for the current version. If this test fails you changed the prompt:
# bump PROMPT_VERSION and record the new hash here, so rows stay traceable.
FINGERPRINTS = {"v1": "6683c39fdc6737830e0c01d1a6a79de8a4d7e3576e05722717f82c2c53dbc690"}

# Query-like text from this project's own documents. A human writer may well type
# these, so the prompt must stay far from them.
PROJECT_QUERIES = [
    "mera refund kab aayega",
    "account band kaise karein",
    "kab aayega",
    "kaise karein",
    "mera paisa kab aayega",
    "refund status kaise check karein",
    "yaar pan card kho gaya ab kya karu",
    "mera आधार update",
    "sim port kaise kare",
    "order cancel kiya paisa wapas kab milega",
    "aadhaar me mobile number kaise badle",
]


def doc(title: str = "Title", text: str = "Some answer text.") -> Doc:
    return Doc(
        doc_id="d1",
        source_id="s",
        domain="tax",
        lang="en",
        title=title,
        text=text,
        url="https://example.test",
        split="train",
    )


def test_about_eight_queries_are_requested():
    assert 7 <= total_queries() <= 9


def test_style_names_are_the_project_tags():
    assert {style.name for style in STYLES} <= set(QUERY_TAGS)


def test_every_requested_style_is_in_the_prompt():
    user = build_messages(doc())[1]["content"]
    required = {"roman_hindi", "code_mixed", "short", "long", "casual", "mixed_script"}
    assert required == {style.name for style in STYLES}
    for style in STYLES:
        assert f"- {style.name}: {style.count}," in user


def test_the_schema_pins_the_count_of_each_style():
    schema = QueryBatch.model_json_schema()
    for style in STYLES:
        field = schema["properties"][style.name]
        assert (field["minItems"], field["maxItems"]) == (style.count, style.count)
    assert set(schema["required"]) == {"situation"} | {style.name for style in STYLES}


def test_the_reply_opens_with_the_situation():
    # Grammar-constrained output follows the schema's order. The model must state
    # the person's need before it writes queries, not after.
    assert next(iter(QueryBatch.model_json_schema()["properties"])) == "situation"


@pytest.mark.parametrize("example", EXAMPLES)
def test_every_worked_example_fits_the_schema_it_teaches(example):
    QueryBatch.model_validate(example)


@pytest.mark.parametrize("example", EXAMPLES)
def test_examples_teach_the_lengths_the_prompt_asks_for(example):
    # Models copy an example's length more readily than a stated word count.
    limits = {
        "roman_hindi": (4, 7),
        "code_mixed": (4, 7),
        "short": (2, 3),
        "long": (10, 14),
        "casual": (4, 7),
        "mixed_script": (4, 7),
    }
    for style, (low, high) in limits.items():
        for text in example[style]:
            assert low <= len(text.split()) <= high, text


@pytest.mark.parametrize("example", EXAMPLES)
def test_mixed_script_examples_use_one_hindi_script_word(example):
    for text in example["mixed_script"]:
        assert sum(has_devanagari(word) for word in text.split()) == 1, text


def test_no_query_opening_repeats_across_examples():
    # The pool exists to stop one habit spreading, so it must not share one itself.
    openings = Counter(" ".join(text.split()[:2]) for text in EXAMPLE_QUERIES)
    assert openings.most_common(1)[0][1] == 1


def test_documents_are_spread_across_the_examples():
    docs = [doc().model_copy(update={"doc_id": f"doc-{index}"}) for index in range(200)]
    used = Counter(EXAMPLES.index(example_for(item)) for item in docs)
    assert set(used) == set(range(len(EXAMPLES)))
    assert min(used.values()) > 20


def test_a_document_always_gets_the_same_example():
    assert example_for(doc()) is example_for(doc())


def test_the_chosen_example_reaches_the_prompt():
    user = build_messages(doc())[1]["content"]
    assert example_for(doc())["short"][0] in user
    others = [item for item in EXAMPLES if item is not example_for(doc())]
    assert not any(item["short"][0] in user for item in others)


def test_the_prompt_forbids_copying_and_formal_words():
    user = build_messages(doc())[1]["content"]
    assert "Do not copy its phrases" in user
    assert "kripya" in user
    assert "not from the document" in user


def test_document_title_and_text_reach_the_prompt():
    user = build_messages(doc("Lost card?", "Call the helpline at once."))[1]["content"]
    assert "Lost card?\nCall the helpline at once." in user


def test_a_huge_document_is_cut():
    user = build_messages(doc(text="x" * (MAX_DOC_CHARS * 3)))[1]["content"]
    assert "x" * (MAX_DOC_CHARS - 10) in user
    assert "x" * (MAX_DOC_CHARS + 10) not in user


def test_prompt_text_is_tied_to_its_version():
    assert FINGERPRINTS[PROMPT_VERSION] == prompt_fingerprint()


def test_example_is_far_from_project_queries():
    assert find_leaks(EXAMPLE_QUERIES, PROJECT_QUERIES) == []


def test_example_is_far_from_the_readme():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    quoted = [line for line in readme.splitlines() if line.strip()]
    assert find_leaks(EXAMPLE_QUERIES, quoted) == []


def test_example_stays_off_the_corpus_topics():
    words = json.dumps(EXAMPLES, ensure_ascii=False).lower()
    for topic in ("refund", "tax", "pan", "aadhaar", "bank", "flight", "kisan", "pension"):
        assert f" {topic} " not in words


@pytest.mark.skipif(
    not Path(TESTSET_DIR / "queries.jsonl").exists(), reason="the benchmark is not written yet"
)
def test_example_is_far_from_the_real_benchmark():
    texts = [query.text for query in read_jsonl(TESTSET_DIR / "queries.jsonl", Query)]
    assert find_leaks(EXAMPLE_QUERIES, texts) == []
