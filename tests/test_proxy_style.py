import hashlib
import io
import json
import zipfile
from pathlib import Path

import httpx
import pytest

from hinglish_search.corpus.fetch import PoliteClient
from hinglish_search.proxy import style
from hinglish_search.proxy.style import (
    CHAT_FORMS,
    build_reference,
    measure,
    read_mediq_rows,
    style_report,
)

FIXTURES = Path(__file__).parent / "fixtures" / "proxy"


def archive_of(csv_text, name=style.MEDIQ_CSV):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zipped:
        zipped.writestr(name, csv_text)
    return buffer.getvalue()


def fixture_rows():
    text = (FIXTURES / "mediq_sample.csv").read_text(encoding="utf-8")
    return read_mediq_rows(archive_of(text))


@pytest.fixture
def reference_path(tmp_path):
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(build_reference(fixture_rows(), {"name": "fixture"})))
    return path


def test_measure_counts_forms_as_whole_words_in_any_case():
    forms = measure(["NHI pata", "kbc nhi?", "form kb aayega"])["chat_forms"]
    assert (forms["nhi/nahi"]["short"], forms["kb/kab"]["short"]) == (2, 1)


def test_measure_counts_a_form_next_to_punctuation():
    assert measure(["fees h?"])["chat_forms"]["h/hai"]["short"] == 1


def test_measure_counts_question_marks_only_at_the_end():
    share = measure(["kab hoga?", "kab? hoga", "kab hoga ?  "])["ending_in_question_mark_share"]
    assert share == pytest.approx(2 / 3)


def test_ten_words_is_the_first_long_length():
    nine = " ".join(["word"] * 9)
    ten = " ".join(["word"] * 10)
    assert measure([nine])["with_10_plus_words_share"] == 0
    assert measure([ten])["with_10_plus_words_share"] == 1


def test_measure_takes_the_median_word_count():
    assert measure(["a", "a b", "a b c d"])["median_words"] == 2


def test_measure_counts_mixed_script_only_when_both_scripts_appear():
    share = measure(["mera आधार update", "मेरा आधार", "mera aadhaar"])["mixed_script_share"]
    assert share == pytest.approx(1 / 3)


def test_measure_keeps_only_numbers():
    result = measure(["a very particular private question"])
    assert "particular" not in json.dumps(result)


def test_read_rejects_a_table_missing_a_column():
    with pytest.raises(ValueError, match="columns"):
        read_mediq_rows(archive_of("id,question\n1,kab\n"))


def test_read_rejects_a_row_without_consent():
    table = "question,ai_language,consent\nkab hoga,hi-Latn,false\n"
    with pytest.raises(ValueError, match="consent"):
        read_mediq_rows(archive_of(table))


def test_reference_counts_a_repeated_question_once():
    reference = build_reference(fixture_rows(), {})
    assert reference["chat_forms"]["kb/kab"]["short"] == 1
    assert reference["texts"] == 4


def test_reference_keeps_the_flat_table_the_annotator_reads():
    reference = build_reference(fixture_rows(), {"name": "fixture"})
    assert (reference["forms"]["nhi"], reference["forms"]["nahi"]) == (2, 1)
    assert reference["source"]["name"] == "fixture"


def test_reference_reads_forms_from_roman_questions_only():
    reference = build_reference(fixture_rows(), {})
    assert reference["chat_forms"]["kb/kab"]["long"] == 0  # only in an English question
    assert reference["chat_forms"]["kese/kaise"]["long"] == 0  # only in a hi-en question


def test_mixed_script_share_is_taken_over_hindi_bearing_questions():
    reference = build_reference(fixture_rows(), {})
    assert reference["mixed_script_share"] == pytest.approx(1 / 6)
    assert reference["hindi_bearing_questions"] == 6


def test_reference_holds_no_question_text():
    rows = [{"question": "zqxsecret kb aayega", "ai_language": "hi-Latn"}]
    written = json.dumps(build_reference(rows, {}), ensure_ascii=False)
    assert "zqxsecret" not in written
    assert "aayega" not in written


def test_report_compares_the_shape_of_both_sides(reference_path):
    report = style_report(["kab hoga?", "kab hoga bhai"], reference_path)
    assert report["n_texts"] == 2
    assert report["median_words"] == {"texts": 2.5, "reference": 5.0}
    assert report["ending_in_question_mark_share"] == {"texts": 0.5, "reference": 0.25}
    assert report["with_10_plus_words_share"] == {"texts": 0.0, "reference": 0.25}
    assert report["mixed_script_share"] == {"texts": 0.0, "reference": pytest.approx(1 / 6)}


def test_report_gives_each_chat_form_its_share_on_both_sides(reference_path):
    report = style_report(["nhi pata", "nhi hua", "nahi hua"], reference_path)
    assert report["chat_forms"]["nhi/nahi"] == {
        "texts": {"short": 2, "long": 1, "short_share": pytest.approx(2 / 3)},
        "reference": {"short": 2, "long": 1, "short_share": pytest.approx(2 / 3)},
    }


def test_report_covers_every_chat_form(reference_path):
    report = style_report(["kuch bhi"], reference_path)
    assert set(report["chat_forms"]) == {f"{short}/{long}" for short, long in CHAT_FORMS}


def test_a_form_that_never_appears_has_no_share(reference_path):
    report = style_report(["kuch bhi"], reference_path)
    assert report["chat_forms"]["nhi/nahi"]["texts"]["short_share"] is None


def test_a_report_on_nothing_is_an_error(reference_path):
    with pytest.raises(ValueError, match="at least one text"):
        style_report([], reference_path)


def test_a_missing_reference_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        style_report(["kab hoga"], tmp_path / "missing.json")


def test_report_is_plain_json(reference_path):
    json.dumps(style_report(["nhi pata?"], reference_path))


def run_build(tmp_path, archive):
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, content=archive)

    client = PoliteClient(
        cache_dir=tmp_path / "cache",
        delay_seconds=0,
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    with client:
        return style.build(client, tmp_path / "external" / "tokens.json")


def fixture_archive(monkeypatch):
    archive = archive_of((FIXTURES / "mediq_sample.csv").read_text(encoding="utf-8"))
    monkeypatch.setattr(style, "MEDIQ_SHA256", hashlib.sha256(archive).hexdigest())
    return archive


def test_build_writes_a_reference_style_report_can_read(tmp_path, monkeypatch):
    archive = fixture_archive(monkeypatch)
    expected = {"rows": 8, "roman_rows": 5, "roman_questions": 4}
    monkeypatch.setattr(style, "EXPECTED_COUNTS", expected)
    counts = run_build(tmp_path, archive)
    assert counts["roman_questions"] == 4
    report = style_report(["nhi pata"], tmp_path / "external" / "tokens.json")
    assert report["chat_forms"]["h/hai"]["reference"]["short"] == 1
    assert json.loads((tmp_path / "external" / "tokens.json").read_text())["source"]["licence"]


def test_a_moved_count_stops_the_build_before_writing(tmp_path, monkeypatch):
    archive = fixture_archive(monkeypatch)
    with pytest.raises(ValueError, match="counts moved"):
        run_build(tmp_path, archive)
    assert not (tmp_path / "external").exists()
