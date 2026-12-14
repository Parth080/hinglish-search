import csv
import json

import pytest

from hinglish_search.gen.clean import (
    EXAMPLE_SET,
    QA_ROWS,
    check_prompt_example,
    clean_rows,
    clean_run,
    describe,
    load_protected_texts,
    write_qa_sample,
)
from hinglish_search.gen.prompts import EXAMPLE_QUERIES, EXAMPLES
from hinglish_search.schema import Doc, Query, TrainQuery, read_jsonl, write_jsonl


def doc(doc_id: str, split: str = "train", group: str | None = None) -> Doc:
    return Doc(
        doc_id=doc_id,
        source_id="s",
        domain="tax",
        lang="en",
        title=f"Title of {doc_id}",
        text="Answer text. " * 80,
        url=f"https://example.test/{doc_id}",
        group_id=group or doc_id,
        split=split,
    )


def row(text: str, doc_id: str = "d1") -> TrainQuery:
    return TrainQuery(text=text, doc_id=doc_id, style="casual", generator="g", prompt_version="v1")


def query(text: str, query_id: str = "q1", split: str | None = None) -> Query:
    return Query(query_id=query_id, text=text, provenance="human", author="w1", split=split)


PROTECTED = {
    "testset": ["bijli ka bill galat aaya hai kya karu"],
    "proxy": ["set an alarm for six in the morning"],
}
DOCS = [doc("d1"), doc("d2"), doc("held", "heldout"), doc("source", "heldout_source")]


def test_rows_on_held_out_documents_are_removed():
    # The corpus can be rebuilt after a run, so these rows can really occur.
    rows = [row("pehli query yaha", "d1"), row("doosri query", "held"), row("teesri", "source")]
    kept, report = clean_rows(rows, DOCS, PROTECTED)
    assert [item.doc_id for item in kept] == ["d1"]
    assert report.not_train == 2


def test_rows_on_documents_gone_from_the_corpus_are_removed():
    kept, report = clean_rows([row("purani query", "gone")], DOCS, PROTECTED)
    assert kept == []
    assert report.not_train == 1


def test_repeats_are_removed_with_the_core_rule():
    kept, report = clean_rows([row("wahi query"), row("Wahi  QUERY")], DOCS, PROTECTED)
    assert len(kept) == 1
    assert report.repeats == 1


def test_one_text_on_two_answers_is_removed_everywhere():
    rows = [row("wahi query", "d1"), row("wahi query", "d2")]
    kept, report = clean_rows(rows, DOCS, PROTECTED)
    assert kept == []
    assert report.ambiguous == 2


def test_translations_share_an_answer_so_they_are_not_ambiguous():
    docs = [doc("d1", group="g"), doc("d2", group="g")]
    rows = [row("wahi query", "d1"), row("wahi query", "d2")]
    kept, report = clean_rows(rows, docs, PROTECTED)
    assert len(kept) == 1
    assert (report.ambiguous, report.repeats) == (0, 1)


@pytest.mark.parametrize(
    ("set_name", "text"),
    [
        ("testset", "bijli ka bill galat aya h kya kru"),
        ("proxy", "set an alarm for six in the morning"),
    ],
)
def test_leaks_are_removed_for_every_protected_set(set_name, text):
    kept, report = clean_rows([row(text), row("bilkul alag sawal")], DOCS, PROTECTED)
    assert [item.text for item in kept] == ["bilkul alag sawal"]
    assert report.leaks_by_set == {set_name: 1}


def test_rows_echoing_the_prompt_example_are_removed():
    kept, report = clean_rows([row(EXAMPLE_QUERIES[0])], DOCS, PROTECTED)
    assert kept == []
    assert report.leaks_by_set == {EXAMPLE_SET: 1}


@pytest.mark.parametrize("example", EXAMPLES)
def test_echoes_of_every_example_in_the_pool_are_removed(example):
    kept, report = clean_rows([row(example["long"][0])], DOCS, PROTECTED)
    assert kept == []
    assert report.leaks_by_set == {EXAMPLE_SET: 1}


def test_the_report_adds_up():
    rows = [
        row("alag sawal ek", "d1"),
        row("alag sawal ek", "d1"),
        row("held wali", "held"),
        row("bijli ka bill galat aaya hai kya karu", "d2"),
    ]
    kept, report = clean_rows(rows, DOCS, PROTECTED)
    removed = report.not_train + report.repeats + report.ambiguous
    assert report.rows_in == removed + sum(report.leaks_by_reason.values()) + report.rows_out
    assert report.rows_out == len(kept) == 1
    assert report.leaks_by_reason == {"exact": 1}


def test_a_prompt_example_matching_a_benchmark_query_raises():
    protected = {"testset": [EXAMPLE_QUERIES[3]], "proxy": ["something else entirely"]}
    with pytest.raises(ValueError, match="contaminated"):
        check_prompt_example(protected)
    with pytest.raises(ValueError, match="contaminated"):
        clean_rows([row("koi sawal")], DOCS, protected)


def test_a_clean_prompt_passes_the_benchmark_check():
    check_prompt_example(PROTECTED)


def write_sets(testset, proxy, queries, no_answer=None, proxy_queries=None):
    write_jsonl(testset / "queries.jsonl", queries)
    if no_answer:
        write_jsonl(testset / "no_answer.jsonl", no_answer)
    if proxy_queries:
        write_jsonl(proxy / "top" / "queries.jsonl", proxy_queries)


def test_protected_text_covers_dev_test_no_answer_and_every_proxy_set(tmp_path):
    testset, proxy = tmp_path / "testset", tmp_path / "proxy"
    write_sets(
        testset,
        proxy,
        [query("dev wali", "a", "dev"), query("test wali", "b", "test")],
        [query("no answer wali", "c")],
        [query("proxy wali", "d")],
    )
    write_jsonl(proxy / "second" / "queries.jsonl", [query("doosri proxy", "e")])
    protected = load_protected_texts(testset, proxy)
    assert sorted(protected["testset"]) == ["dev wali", "no answer wali", "test wali"]
    assert sorted(protected["proxy"]) == ["doosri proxy", "proxy wali"]


def test_queries_not_yet_split_are_still_protected(tmp_path):
    testset, proxy = tmp_path / "testset", tmp_path / "proxy"
    write_sets(testset, proxy, [query("abhi split nahi")], None, [query("proxy wali")])
    assert load_protected_texts(testset, proxy)["testset"] == ["abhi split nahi"]


def test_a_proxy_query_file_directly_in_the_proxy_folder_counts(tmp_path):
    testset, proxy = tmp_path / "testset", tmp_path / "proxy"
    write_sets(testset, proxy, [query("test wali")])
    write_jsonl(proxy / "queries.jsonl", [query("seedhi proxy")])
    assert load_protected_texts(testset, proxy)["proxy"] == ["seedhi proxy"]


@pytest.mark.parametrize("missing", ["testset", "proxy"])
def test_missing_query_sets_raise_instead_of_passing_everything(tmp_path, missing):
    testset, proxy = tmp_path / "testset", tmp_path / "proxy"
    write_sets(
        testset,
        proxy,
        [] if missing == "testset" else [query("test wali")],
        None,
        [] if missing == "proxy" else [query("proxy wali")],
    )
    with pytest.raises(ValueError, match=missing):
        load_protected_texts(testset, proxy)


def read_csv(path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def many_rows(count: int = 300) -> list[TrainQuery]:
    return [row(f"sawal number {index}") for index in range(count)]


def test_qa_sample_has_the_right_number_of_random_rows(tmp_path):
    path = tmp_path / "qa.csv"
    assert write_qa_sample(many_rows(), DOCS, path) == QA_ROWS
    rows = read_csv(path)
    assert len(rows) == QA_ROWS == 100
    assert len({item["text"] for item in rows}) == 100
    numbers = [int(item["text"].rsplit(" ", 1)[1]) for item in rows]
    assert numbers != sorted(numbers), "must be random, not the first rows"
    assert max(numbers) > 100, "must draw from the whole set"


def test_qa_sample_is_repeatable(tmp_path):
    first, second = tmp_path / "1.csv", tmp_path / "2.csv"
    write_qa_sample(many_rows(), DOCS, first)
    write_qa_sample(many_rows(), DOCS, second)
    assert first.read_bytes() == second.read_bytes()


def test_qa_sample_gives_the_checker_the_document(tmp_path):
    path = tmp_path / "qa.csv"
    write_qa_sample([row("ek sawal")], DOCS, path)
    entry = read_csv(path)[0]
    assert entry["doc_title"] == "Title of d1"
    assert entry["doc_excerpt"].startswith("Answer text.")
    assert len(entry["doc_excerpt"]) <= 300
    assert entry["sounds_real_y_n"] == ""
    assert entry["doc_answers_it_y_n"] == ""


def test_qa_sample_with_few_rows_takes_them_all(tmp_path):
    assert write_qa_sample(many_rows(7), DOCS, tmp_path / "qa.csv") == 7


def test_qa_sample_opens_correctly_with_devanagari(tmp_path):
    path = tmp_path / "qa.csv"
    write_qa_sample([row("आधार kaise")], DOCS, path)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert read_csv(path)[0]["text"] == "आधार kaise"


def test_a_full_clean_run_writes_every_output(tmp_path):
    testset, proxy = tmp_path / "testset", tmp_path / "proxy"
    write_sets(testset, proxy, [query("test wali lambi query")], None, [query("proxy wali query")])
    docs_path = tmp_path / "docs.jsonl"
    write_jsonl(docs_path, DOCS)
    input_path = tmp_path / "noised.jsonl"
    write_jsonl(input_path, [row("achhi query"), row("test wali lambi query"), row("x", "held")])

    report = clean_run(
        input_path,
        docs_path=docs_path,
        testset_dir=testset,
        proxy_dir=proxy,
        output_path=tmp_path / "train" / "clean.jsonl",
        qa_path=tmp_path / "train" / "qa.csv",
        report_path=tmp_path / "train" / "report.json",
    )

    assert [item.text for item in read_jsonl(tmp_path / "train" / "clean.jsonl", TrainQuery)] == [
        "achhi query"
    ]
    assert len(read_csv(tmp_path / "train" / "qa.csv")) == 1
    saved = json.loads((tmp_path / "train" / "report.json").read_text(encoding="utf-8"))
    assert saved["rows_out"] == report.rows_out == 1
    assert saved["not_train"] == 1


def test_a_clean_run_without_query_sets_writes_nothing(tmp_path):
    output = tmp_path / "clean.jsonl"
    with pytest.raises(ValueError, match="query text"):
        clean_run(
            tmp_path / "noised.jsonl",
            testset_dir=tmp_path / "t",
            proxy_dir=tmp_path / "p",
            output_path=output,
        )
    assert not output.exists()


def test_the_description_names_every_removal():
    _, report = clean_rows([row("wahi query"), row("wahi query")], DOCS, PROTECTED)
    text = describe(report)
    for word in ("rows in", "not split=train", "repeats", "ambiguous", "leaks", "rows out"):
        assert word in text


def test_an_opening_above_the_cap_is_cut_to_the_limit_at_random():
    words = [f"w{i}" for i in range(100)]
    rows = [row(f"e filing sawal {i}") for i in range(300)]
    rows += [row(f"{words[i % 100]} {words[i // 100]} alag {i}", "d2") for i in range(1000)]
    kept, report = clean_rows(rows, DOCS, PROTECTED, max_opening_share=0.1)
    filing = [item for item in kept if item.text.startswith("e filing")]
    assert len(filing) == 111  # the most that fits: 111 of 1111 is 0.0999
    assert report.over_opening_cap == 189
    assert report.rows_out == len(kept) == 1111
    again, _ = clean_rows(rows, DOCS, PROTECTED, max_opening_share=0.1)
    assert again == kept  # fixed seed


def test_a_small_set_is_never_capped():
    rows = [row(f"e filing sawal {i}") for i in range(5)]
    kept, report = clean_rows(rows, DOCS, PROTECTED, max_opening_share=0.05)
    assert len(kept) == 5 and report.over_opening_cap == 0


def test_public_mode_requires_both_benchmarks_and_preserves_optional_questions(tmp_path):
    testset, proxy = tmp_path / "testset", tmp_path / "proxy"

    def load():
        return load_protected_texts(testset, proxy, public_benchmarks=True)

    with pytest.raises(ValueError, match="bharat"):
        load()
    for name, size in [("bharat", 100), ("hinglish", 5439)]:
        path = proxy / "external" / name / "revision" / "queries.jsonl"
        rows = [
            Query(query_id=str(i), text=f"{name} {i}", provenance="external", split="test")
            for i in range(size)
        ]
        write_jsonl(path, rows[:-1])
        with pytest.raises(ValueError, match=name):
            load()
        write_jsonl(path, rows)
    assert len(load()["proxy"]) == 5539
    write_jsonl(testset / "queries.jsonl", [query("old query")])
    assert load()["testset"] == ["old query"]
