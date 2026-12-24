from hinglish_search.annotate.topics import TOPICS, topic_by_id, topic_echoes, topics_for
from hinglish_search.corpus.sources import discover_adapters
from hinglish_search.text import tokenize
from test_annotate_support import make_doc

# Words a corpus document would use for the thing itself. A prompt naming one of
# these hands the writer the document's wording.
NAMED_THINGS = {
    "refund", "refunds", "aadhaar", "pan", "itr", "gst", "tds", "upi", "kyc", "emi",
    "tax", "taxes", "flight", "flights", "airline", "airlines", "baggage", "ticket",
    "grievance", "complaint", "scheme", "schemes", "pension", "subsidy", "loan",
    "deposit", "cpgrams", "dgca", "rbi",
}  # fmt: skip


def test_topic_ids_are_unique():
    assert len({topic.topic_id for topic in TOPICS}) == len(TOPICS)


def test_prompts_are_unique():
    assert len({topic.prompt for topic in TOPICS}) == len(TOPICS)


def test_prompts_never_name_the_thing_to_look_up():
    for topic in TOPICS:
        assert not set(tokenize(topic.prompt)) & NAMED_THINGS, topic.topic_id


def test_prompts_are_short_and_show_no_sample_query():
    for topic in TOPICS:
        assert len(tokenize(topic.prompt)) <= 15, topic.topic_id
        assert '"' not in topic.prompt, topic.topic_id


def test_every_prompt_has_a_few_everyday_hints():
    for topic in TOPICS:
        assert 2 <= len(topic.hints) <= 4, topic.topic_id


def test_hints_follow_the_prompt_rules():
    for topic in TOPICS:
        for hint in topic.hints:
            assert not set(tokenize(hint)) & NAMED_THINGS, (topic.topic_id, hint)
            assert len(tokenize(hint)) <= 15, (topic.topic_id, hint)
            assert '"' not in hint, (topic.topic_id, hint)


def test_hints_are_unique():
    hints = [hint for topic in TOPICS for hint in topic.hints]
    assert len(set(hints)) == len(hints)


def test_an_echo_in_a_hint_is_caught():
    topic = next(topic for topic in TOPICS if topic.hints)
    phrase = " ".join(tokenize(topic.hints[0])[:3])
    assert (topic.topic_id, phrase) in topic_echoes([make_doc("d1", text=f"About {phrase} here.")])


def test_the_list_keeps_needs_the_corpus_cannot_answer():
    assert sum(topic.domain is None for topic in TOPICS) >= 4


def test_every_enabled_corpus_domain_has_prompts_under_its_own_name():
    adapters = discover_adapters().values()
    sources = {adapter.source.domain for adapter in adapters if adapter.enabled_by_default}
    assert {topic.domain for topic in TOPICS if topic.domain} == sources


def test_every_writer_gets_every_topic():
    assert sorted(topic.topic_id for topic in topics_for("chai")) == sorted(
        topic.topic_id for topic in TOPICS
    )


def test_each_writer_keeps_one_order_and_writers_differ():
    assert topics_for("chai") == topics_for("chai")
    assert topics_for("chai") != topics_for("bala")


def test_topic_lookup():
    assert topic_by_id(TOPICS[0].topic_id) == TOPICS[0]
    assert topic_by_id("invented") is None


def test_a_prompt_echoing_a_document_is_caught():
    words = tokenize(TOPICS[0].prompt)
    phrase = " ".join(words[:3])
    doc = make_doc("d1", text=f"This page covers {phrase} in some detail.")
    assert topic_echoes([doc]) == [(TOPICS[0].topic_id, phrase)]


def test_an_echo_in_a_title_is_caught_too():
    phrase = " ".join(tokenize(TOPICS[0].prompt)[:3])
    assert topic_echoes([make_doc("d1", title=phrase.title())])


def test_shared_single_words_are_not_an_echo():
    words = tokenize(TOPICS[0].prompt)
    doc = make_doc("d1", text=f"{words[0]} zzz {words[1]} zzz {words[2]}")
    assert topic_echoes([doc]) == []
