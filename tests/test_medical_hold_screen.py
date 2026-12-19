from experiments.pilot.medical_hold_screen import screen


def test_hold_extends_to_questions_from_same_page_only():
    rows = [{"source_id": "source/page.xml#1"}, {"source_id": "source/other.xml#1"}]
    holds = [{"source_id": "source/page.xml#2"}]
    results = list(screen(rows, holds))
    assert [row["source_page_on_hold"] for row in results] == [True, False]
    assert not any(row["training_approved"] for row in results)
