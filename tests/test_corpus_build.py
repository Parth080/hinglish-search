import hashlib
import json
import random

import pytest

from hinglish_search.corpus.build import (
    MIN_TEXT_CHARS,
    assign_groups,
    assign_splits,
    build_corpus,
    check_split_integrity,
    drop_unusable,
    find_links,
    split_components,
)
from hinglish_search.schema import Doc, read_jsonl, write_jsonl

LONG = "When will my income tax refund arrive in my bank account after I file my return?"
SUBJECTS = ["refund", "passport", "licence", "pension", "subsidy", "scholarship", "ration"]


def doc(
    doc_id: str,
    text: str = LONG,
    title: str = "Refund",
    source: str = "s1",
    lang: str = "en",
    pair_key: str | None = None,
    group: str | None = None,
    url: str | None = None,
    domain: str = "tax",
) -> Doc:
    return Doc(
        doc_id=doc_id,
        source_id=source,
        domain=domain,
        lang=lang,
        title=title,
        text=text,
        url=url or f"https://example.gov.in/{doc_id}",
        pair_key=pair_key,
        group_id=group,
    )


def many(count: int, domain: str = "tax") -> list[Doc]:
    """Documents different enough that none of them join a group."""
    return [
        doc(
            f"{domain}{i:03}",
            # A hash, so that titles are unrelated and nothing gets linked.
            title=hashlib.sha256(str(i).encode()).hexdigest(),
            text=f"{SUBJECTS[i % 7]} number {i} " * 6 + f"unique token z{i}q{i * 7}x",
            domain=domain,
        )
        for i in range(count)
    ]


def grouped_many(count: int, domain: str = "tax") -> list[Doc]:
    return [item.model_copy(update={"group_id": item.doc_id}) for item in many(count, domain)]


def test_drop_removes_stubs_and_exact_repeats():
    docs = [doc("a"), doc("b", text="Mere  stub"), doc("c", text=LONG.upper(), title="refund")]
    kept, stats = drop_unusable(docs)
    assert [item.doc_id for item in kept] == ["a"]
    assert stats == {"too_short": 1, "exact_repeats": 1}


def test_minimum_length_is_inclusive():
    exact = "x" * MIN_TEXT_CHARS
    assert len(drop_unusable([doc("a", text=exact)])[0]) == 1
    assert len(drop_unusable([doc("a", text=exact[:-1])])[0]) == 0


def test_translation_pairs_share_a_group():
    english = doc("en1", pair_key="p1")
    hindi = doc(
        "hi1", text="मेरा आयकर रिफंड मेरे बैंक खाते में कब आएगा यह जानना है", lang="hi", pair_key="p1"
    )
    other = doc("zz", text="How do I apply for a new passport from a regional office today?")
    groups = {item.doc_id: item.group_id for item in assign_groups([english, hindi, other])}
    assert groups["en1"] == groups["hi1"] == "en1"
    assert groups["zz"] == "zz"


def test_near_duplicates_across_sources_share_a_group():
    first = doc("a", text=LONG + " Check the status on the portal.", source="s1")
    second = doc("b", text=LONG + " Check the status on the portal!", source="s2")
    groups = assign_groups([first, second])
    assert groups[0].group_id == groups[1].group_id


def test_different_documents_stay_apart():
    docs = [doc("a"), doc("b", text="How do I renew my driving licence at the transport office?")]
    assert len({item.group_id for item in assign_groups(docs)}) == 2


def test_grouping_is_transitive():
    first = doc("a", pair_key="p", lang="hi", text="मेरा आयकर रिफंड मेरे बैंक खाते में कब आएगा यह जानना है")
    second = doc("b", pair_key="p", text=LONG + " Check the status on the portal.")
    third = doc("c", text=LONG + " Check the status on the portal!")
    assert len({item.group_id for item in assign_groups([first, second, third])}) == 1


def test_group_ids_do_not_depend_on_input_order():
    docs = [doc("b", text=LONG + " Portal."), doc("a", text=LONG + " Portal!")]
    assert {item.group_id for item in assign_groups(docs)} == {"a"}
    assert {item.group_id for item in assign_groups(list(reversed(docs)))} == {"a"}


def test_links_catch_a_similar_question_with_a_different_answer():
    first = doc("a", title="How do I file my ITR-1 return online?", text=LONG)
    second = doc(
        "b",
        title="How do I file my ITR-2 return online?",
        text="Select the correct form on the portal and complete each schedule before you submit.",
    )
    assert assign_groups([first, second])[0].group_id != assign_groups([first, second])[1].group_id
    assert find_links([first, second]) == [("a", "b")]


def test_links_catch_a_shared_answer_behind_different_questions():
    first = doc("a", title="Why was my refund delayed by the department?", text=LONG * 2)
    second = doc("b", title="Who can I ask about passport timelines?", text=LONG * 2)
    assert find_links([first, second]) == [("a", "b")]


def test_unrelated_documents_are_not_linked():
    assert find_links(many(5)) == []


def test_components_join_pages_groups_and_links():
    docs = [
        doc("a", url="u1", group="ga"),
        doc("b", url="u1", group="gb"),  # same page as a
        doc("c", url="u2", group="gb"),  # same group as b
        doc("d", url="u3", group="gd"),  # linked to c
        doc("e", url="u4", group="ge"),  # alone
    ]
    components = split_components(docs, links=[("c", "d")])
    assert len({components[name] for name in "abcd"}) == 1
    assert components["e"] != components["a"]


def test_splits_need_groups_first():
    with pytest.raises(ValueError, match="assign_groups"):
        assign_splits([doc("a")])


def test_split_is_repeatable_whatever_the_input_order():
    docs = grouped_many(300)
    shuffled = list(docs)
    random.Random(7).shuffle(shuffled)
    first = {item.doc_id: item.split for item in assign_splits(docs)}
    second = {item.doc_id: item.split for item in assign_splits(shuffled)}
    assert first == second


def test_each_domain_gets_close_to_its_target_share():
    docs = grouped_many(300, "tax") + grouped_many(100, "banking") + grouped_many(50, "travel")
    split = assign_splits(docs)
    for domain, size in (("tax", 300), ("banking", 100), ("travel", 50)):
        held = sum(item.split == "heldout" and item.domain == domain for item in split)
        assert 0.18 <= held / size <= 0.25


def test_a_page_is_never_cut_in_half():
    docs = []
    for page in range(40):
        for index in range(5):
            docs.append(
                doc(f"p{page}q{index}", url=f"https://x.gov.in/{page}", group=f"g{page}{index}")
            )
    split = assign_splits(docs)
    check_split_integrity(split)
    assert {item.split for item in split} == {"train", "heldout"}


def test_a_giant_page_is_not_held_out_by_accident():
    giant = [doc(f"g{i}", url="https://x.gov.in/big", group=f"gg{i}") for i in range(100)]
    small = grouped_many(20)
    split = {item.doc_id: item.split for item in assign_splits(giant + small)}
    assert all(split[f"g{i}"] == "train" for i in range(100))


def test_linked_pages_stay_on_one_side():
    docs = grouped_many(50)
    links = [(docs[i].doc_id, docs[i + 1].doc_id) for i in range(0, 48, 2)]
    split = assign_splits(docs, links=links)
    check_split_integrity(split, links)


def test_whole_source_can_be_held_out():
    docs = [doc("a", source="kept", group="g1"), doc("b", source="hidden", group="g2")]
    sides = {item.doc_id: item.split for item in assign_splits(docs, ["hidden"], fraction=0.0)}
    assert sides == {"a": "train", "b": "heldout_source"}


def test_copy_of_a_heldout_source_document_cannot_reach_training():
    # This is the sneaky one: the same FAQ published by a training source.
    docs = [doc("a", source="kept", group="g"), doc("b", source="hidden", group="g")]
    split = assign_splits(docs, ["hidden"], fraction=0.0)
    assert {item.split for item in split} == {"heldout_source"}


def test_page_linked_to_a_heldout_source_cannot_reach_training():
    docs = [doc("a", source="kept", group="g1"), doc("b", source="hidden", group="g2")]
    split = assign_splits(docs, ["hidden"], fraction=0.0, links=[("a", "b")])
    assert {item.split for item in split} == {"heldout_source"}


def test_integrity_check_catches_a_straddling_group():
    bad = [
        doc("a", group="g").model_copy(update={"split": "train"}),
        doc("b", group="g").model_copy(update={"split": "heldout"}),
    ]
    with pytest.raises(ValueError, match="straddle"):
        check_split_integrity(bad)


def test_integrity_check_catches_a_straddling_page():
    bad = [
        doc("a", group="g1", url="u").model_copy(update={"split": "train"}),
        doc("b", group="g2", url="u").model_copy(update={"split": "heldout"}),
    ]
    with pytest.raises(ValueError, match="straddle"):
        check_split_integrity(bad)


def test_integrity_check_catches_a_straddling_link():
    bad = [
        doc("a", group="g1").model_copy(update={"split": "train"}),
        doc("b", group="g2").model_copy(update={"split": "heldout"}),
    ]
    with pytest.raises(ValueError, match="links straddle"):
        check_split_integrity(bad, [("a", "b")])


def test_build_writes_a_validated_corpus_and_report(tmp_path):
    raw = tmp_path / "raw"
    write_jsonl(raw / "one.jsonl", many(30))
    write_jsonl(
        raw / "two.jsonl",
        [
            item.model_copy(update={"doc_id": f"t{i}", "source_id": "two"})
            for i, item in enumerate(many(5))
        ],
    )
    docs_path = tmp_path / "docs.jsonl"
    report_path = tmp_path / "report.json"
    report = build_corpus(["one", "two"], [], raw, docs_path, report_path)

    built = read_jsonl(docs_path, Doc)
    assert all(item.group_id and item.split for item in built)
    assert report.documents == len(built)
    check_split_integrity(built)
    # The exact copies in "two" repeat "one", so they are dropped, not grouped.
    assert report.dropped["exact_repeats"] == 5
    assert json.loads(report_path.read_text())["documents"] == report.documents
    assert report.components == 30
    assert sum(report.by_domain_and_split["tax"].values()) == 30


def test_build_rejects_a_heldout_source_outside_the_build(tmp_path):
    with pytest.raises(ValueError, match="not in the build"):
        build_corpus(["one"], ["two"], tmp_path, tmp_path / "d.jsonl", tmp_path / "r.json")
