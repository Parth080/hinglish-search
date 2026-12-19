from experiments.pilot.medical_templates import template


def test_template_preserves_condition_and_question_type():
    out = template("What are the symptoms of Skin Cancer ?", "example")
    assert "Skin Cancer" in out
    assert "lakshan" in out or "symptoms" in out
    assert template("An unsupported question", "example") is None
