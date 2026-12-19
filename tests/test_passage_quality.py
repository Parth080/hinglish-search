from experiments.pilot.passage_quality import flags


def test_flags_procedure_hazards_instead_of_at_risk_people():
    assert "procedure_risk_not_who" in flags(
        "Who is at risk for Electrocardiogram? ?", "An electrocardiogram has no serious risks."
    )


def test_flags_unrelated_passages_and_type_lists():
    assert "low_condition_overlap" in flags("What is (are) Spinal Cord Diseases ?", "A sunny day.")
    assert "types_may_not_define" in flags(
        "What is (are) Urinary Incontinence ?", "There are different types of urinary incontinence."
    )
    assert "definition_may_be_indirect" in flags(
        "What is (are) Glomerular Diseases ?",
        "Renal failure is a loss of kidney function. Glomerular diseases can cause it.",
    )
