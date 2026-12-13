import csv
import io

import pytest

from hinglish_search.annotate.forms import (
    GRANT_TITLE,
    PSEUDONYM_TITLE,
    AllocationError,
    allocate,
    apps_script,
    coverage_counts,
    import_form,
)
from hinglish_search.annotate.store import Refused, Store
from hinglish_search.annotate.topics import TOPICS

IDS = [topic.topic_id for topic in TOPICS]
ALL_CODES = ["A", "B", "C", "D", "E"]


def test_each_writer_gets_fifty_different_situations_from_the_hundred():
    assignment = allocate(IDS, seed=13)
    assert sorted(assignment) == ALL_CODES
    for topics in assignment.values():
        assert len(topics) == 50
        assert len(set(topics)) == 50
        assert set(topics) <= set(IDS)


def test_every_situation_goes_to_two_or_three_writers():
    counts = coverage_counts(allocate(IDS, seed=13))
    assert set(counts) == set(IDS)
    assert set(counts.values()) <= {2, 3}
    assert sum(counts.values()) == 250


def test_the_same_seed_gives_the_same_split_and_another_seed_differs():
    assert allocate(IDS, seed=7) == allocate(IDS, seed=7)
    assert allocate(IDS, seed=7) != allocate(IDS, seed=8)


def test_impossible_sizes_are_refused():
    with pytest.raises(AllocationError):
        allocate(IDS[:10], seed=1)  # five writers of fifty cannot fit ten situations


def test_the_form_script_creates_one_form_per_writer_with_their_own_situations():
    assignment = allocate(IDS, seed=13)
    script = apps_script(assignment)
    assert "createAllForms" in script
    assert script.count('"id": ') == 250  # 5 writers x 50 situations
    for code in ALL_CODES:
        assert f'"{code}": [' in script
    first = assignment["A"][0]
    assert f'"id": "{first}"' in script


# Import tests use a small, made-up allocation with real situation ids.
TWO_SITUATIONS = {"A": [IDS[0], IDS[1]], "B": [IDS[2]]}


def _csv(rows: list[dict[str, str]], topic_ids=(IDS[0], IDS[1])) -> str:
    headers = ["Timestamp", PSEUDONYM_TITLE, GRANT_TITLE]
    for topic_id in topic_ids:
        headers += [f"[{topic_id}] question 1", f"[{topic_id}] question 2"]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=headers)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue()


def _row(name, grant="I agree", timestamp="11/25/2026 10:00:00", **answers):
    row = {"Timestamp": timestamp, PSEUDONYM_TITLE: name, GRANT_TITLE: grant}
    row.update(answers)
    return row


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path)


def _rows(store):
    return store.queries()


def test_a_valid_row_adds_each_answer_under_its_situation(store):
    content = _csv(
        [
            _row(
                "kesar",
                **{
                    f"[{IDS[0]}] question 1": "mera refund kab aayega",
                    f"[{IDS[0]}] question 2": "refund ka status kaise check karu",
                    f"[{IDS[1]}] question 1": "pan card kho gaya reprint kaise kare",
                },
            )
        ]
    )
    report = import_form(store, "A", content, TWO_SITUATIONS)
    assert report.added == 3
    rows = _rows(store)
    assert {row.author for row in rows} == {"kesar"}
    assert sorted(row.situation for row in rows) == sorted([IDS[0], IDS[0], IDS[1]])
    assert {row.provenance for row in rows} == {"human"}


def test_blank_answers_are_counted_and_not_added(store):
    content = _csv([_row("kesar", **{f"[{IDS[0]}] question 1": "mera refund kab aayega"})])
    report = import_form(store, "A", content, TWO_SITUATIONS)
    assert report.added == 1
    assert report.blank == 3


def test_a_row_without_the_grant_is_refused_and_adds_nothing(store):
    content = _csv(
        [_row("kesar", grant="", **{f"[{IDS[0]}] question 1": "mera refund kab aayega"})]
    )
    report = import_form(store, "A", content, TWO_SITUATIONS)
    assert report.added == 0
    assert any("grant" in line for line in report.rejected)
    assert _rows(store) == []


def test_an_answer_for_someone_elses_situation_is_refused(store):
    content = _csv(
        [_row("kesar", **{f"[{IDS[2]}] question 1": "bag nahi aaya"})],
        topic_ids=(IDS[2],),
    )
    report = import_form(store, "A", content, TWO_SITUATIONS)
    assert report.added == 0
    assert any(IDS[2] in line for line in report.rejected)


def test_importing_the_same_file_twice_adds_nothing_new(store):
    content = _csv([_row("kesar", **{f"[{IDS[0]}] question 1": "mera refund kab aayega"})])
    import_form(store, "A", content, TWO_SITUATIONS)
    again = import_form(store, "A", content, TWO_SITUATIONS)
    assert again.added == 0
    assert again.already_in_set == 1
    assert len(_rows(store)) == 1


def test_only_the_latest_submission_of_a_person_counts(store):
    content = _csv(
        [
            _row(
                "kesar",
                timestamp="11/25/2026 10:00:00",
                **{f"[{IDS[0]}] question 1": "pehla sawal"},
            ),
            _row(
                "kesar",
                timestamp="11/25/2026 11:00:00",
                **{f"[{IDS[0]}] question 1": "doosra sawal"},
            ),
        ]
    )
    report = import_form(store, "A", content, TWO_SITUATIONS)
    assert report.submissions == 2
    assert [row.text for row in _rows(store)] == ["doosra sawal"]
    assert any("earlier submission" in line for line in report.rejected)


def test_a_file_that_is_not_a_writer_form_is_refused(store):
    with pytest.raises(Refused):
        import_form(store, "A", "query,writer\nmera refund,kesar\n", TWO_SITUATIONS)


def test_an_unknown_writer_code_is_refused(store):
    with pytest.raises(Refused):
        import_form(store, "Z", _csv([]), TWO_SITUATIONS)
