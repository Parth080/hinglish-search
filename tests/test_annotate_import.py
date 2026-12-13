import pytest

from hinglish_search.annotate.importer import import_csv
from hinglish_search.annotate.store import Refused, StageError, Store
from hinglish_search.annotate.writing import TAG_LABELS, sign_in
from hinglish_search.testset import freeze_queries, validate_queries
from test_annotate_support import write_queries

FORM_EXPORT = (
    "Timestamp,Email Address,Your query,Your pseudonym,Tags,I grant CC BY 4.0\n"
    "2026/11/01 10:00:00,ram@example.com,mera paisa kab aayega,Chai,"
    '"Like talking to a friend, typo",Yes\n'
    "2026/11/01 10:05:00,sita@example.com,flight ka paisa wapas,bala,,Yes\n"
)


def test_a_form_export_becomes_human_rows_with_pseudonyms(tmp_path):
    store = Store(tmp_path)
    report = import_csv(store, FORM_EXPORT)
    assert report.added == 2
    first, second = store.queries()
    assert (first.text, first.author, first.provenance) == (
        "mera paisa kab aayega",
        "chai",
        "human",
    )
    assert first.tags == ["typo", "casual"]
    assert second.author == "bala"
    assert validate_queries(store.queries()) == []


def test_every_tag_label_survives_a_forms_comma_joined_cell(tmp_path):
    cell = ", ".join(TAG_LABELS.values())
    store = Store(tmp_path)
    import_csv(store, f'query,writer,tags\nmera paisa kab aayega,chai,"{cell}"\n', grants_held=True)
    assert set(store.queries()[0].tags) == set(TAG_LABELS)


def test_columns_a_form_also_collects_never_reach_the_set(tmp_path):
    store = Store(tmp_path)
    import_csv(store, FORM_EXPORT)
    stored = [path.read_text(encoding="utf-8") for path in tmp_path.iterdir() if path.is_file()]
    assert "example.com" not in "".join(stored)
    assert "2026/11/01" not in "".join(stored)


def test_plain_column_names_work(tmp_path):
    store = Store(tmp_path)
    assert import_csv(store, "query,writer\nmera paisa,chai\n", grants_held=True).added == 1


def test_a_byte_order_mark_does_not_break_a_quoted_first_header(tmp_path):
    # Left in place, the mark hides the opening quote and shifts every column.
    content = '\ufeff"Your query, as typed",writer\n"mera paisa, kab aayega",chai\n'
    store = Store(tmp_path)
    import_csv(store, content, grants_held=True)
    assert [query.text for query in store.queries()] == ["mera paisa, kab aayega"]


def test_a_header_naming_both_columns_is_read_as_the_writer(tmp_path):
    content = "Pseudonym for your query,Query\nchai,mera paisa\n"
    store = Store(tmp_path)
    import_csv(store, content, grants_held=True)
    assert store.queries()[0].author == "chai"
    assert store.queries()[0].text == "mera paisa"


def test_a_csv_without_the_needed_columns_is_refused(tmp_path):
    with pytest.raises(Refused, match="query and a writer"):
        import_csv(Store(tmp_path), "name,email\nRam,ram@example.com\n")


def test_importing_the_same_export_twice_adds_nothing(tmp_path):
    store = Store(tmp_path)
    import_csv(store, FORM_EXPORT)
    report = import_csv(store, FORM_EXPORT)
    assert (report.added, report.already_in_set) == (0, 2)
    assert len(store.queries()) == 2


def test_a_query_typed_twice_in_one_file_is_kept_once(tmp_path):
    content = "query,writer,grant\nmera paisa,chai,yes\nMERA  paisa,chai,yes\n"
    store = Store(tmp_path)
    report = import_csv(store, content)
    assert (report.added, report.already_in_set) == (1, 1)


def test_rows_already_written_in_the_app_are_skipped(tmp_path):
    store = Store(tmp_path)
    write_queries(store, {"chai": ["mera paisa"]})
    assert import_csv(store, "query,writer\nmera paisa,chai\n").already_in_set == 1


def test_blank_rows_are_counted_not_rejected(tmp_path):
    report = import_csv(Store(tmp_path), "query,writer\n   ,chai\n,\n", grants_held=True)
    assert (report.added, report.blank, report.rejected) == (0, 2, [])


def test_a_bad_row_is_named_by_line_and_the_rest_still_import(tmp_path):
    content = (
        "query,writer\n"
        "mera paisa,chai\n"
        "mera number 9876543210 hai,chai\n"
        "dusra sawal,Ram Kumar\n"
        "tag wala,chai\n"
    )
    store = Store(tmp_path)
    report = import_csv(store, content, grants_held=True)
    assert report.added == 2
    assert report.rejected[0].startswith("line 3:")
    assert report.rejected[1].startswith("line 4:")
    assert "rejected 2" in report.summary()
    assert report.rejected[0] in report.summary()


def test_an_unknown_tag_rejects_only_its_row(tmp_path):
    content = "query,writer,tags\nmera paisa,chai,vibes\ndusra sawal,chai,typo\n"
    store = Store(tmp_path)
    report = import_csv(store, content, grants_held=True)
    assert report.added == 1
    assert "vibes" in report.rejected[0]


def test_machine_tags_are_set_on_imported_rows(tmp_path):
    store = Store(tmp_path)
    import_csv(store, "query,writer\nmera आधार update karna hai,chai\n", grants_held=True)
    assert store.queries()[0].tags == ["mixed_script"]


def test_no_grant_means_no_row(tmp_path):
    store = Store(tmp_path)
    report = import_csv(store, "query,writer\nmera paisa,chai\n")
    assert report.added == 0
    assert "CC BY 4.0" in report.rejected[0]
    assert store.queries() == []


def test_an_unticked_grant_column_is_not_a_grant(tmp_path):
    store = Store(tmp_path)
    report = import_csv(store, "query,writer,grant\nmera paisa,chai,No\ndusra,bala,\n")
    assert report.added == 0
    assert store.granted() == set()


def test_a_ticked_grant_column_is_recorded_as_from_the_form(tmp_path):
    store = Store(tmp_path)
    import_csv(store, "query,writer,grant\nmera paisa,chai,Yes\n")
    assert '"via": "form"' in store.path("grants.jsonl").read_text(encoding="utf-8")


def test_a_grant_held_elsewhere_is_recorded_as_such(tmp_path):
    store = Store(tmp_path)
    import_csv(store, "query,writer\nmera paisa,chai\n", grants_held=True)
    assert '"via": "held"' in store.path("grants.jsonl").read_text(encoding="utf-8")


def test_a_grant_on_record_covers_later_imports(tmp_path):
    store = Store(tmp_path)
    sign_in(store, "chai", grant=True)
    assert import_csv(store, "query,writer\nmera paisa,chai\n").added == 1


def test_a_rejected_row_records_no_grant(tmp_path):
    store = Store(tmp_path)
    import_csv(store, "query,writer,grant\nmera number 9876543210 hai,chai,Yes\n")
    assert store.granted() == set()


def test_importing_after_the_freeze_is_refused(tmp_path):
    store = Store(tmp_path)
    write_queries(store, {"chai": ["mera paisa"]})
    freeze_queries("v1.0", tmp_path)
    with pytest.raises(StageError, match="frozen"):
        import_csv(store, "query,writer\nnaya sawal,chai\n", grants_held=True)
    assert len(store.queries()) == 1
