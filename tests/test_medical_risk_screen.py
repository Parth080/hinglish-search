from experiments.pilot.medical_risk_screen import flags


def test_flags_medical_claims_for_review():
    result = flags("What are the treatments?", "There is currently no cure for infants.")
    assert {
        "treatment_or_medication",
        "possible_time_sensitive_claim",
        "urgent_or_vulnerable_context",
    }.issubset(result)


def test_flags_numeric_and_contact_information():
    result = flags("What is it?", "About 25% are affected. Contact jane@example.com.")
    assert {"numeric_medical_claim", "possible_contact_or_identifier"}.issubset(result)


def test_returns_no_flags_for_basic_description():
    assert flags("What is it?", "It is a condition.") == []


def test_flags_hindi_treatment_urgent_and_numeric_claims():
    result = flags("दवा क्या है?", "गर्भवती मरीज को तुरंत २० मिलीग्राम दवा दी गई।")
    assert {
        "treatment_or_medication",
        "urgent_or_vulnerable_context",
        "numeric_medical_claim",
    }.issubset(result)
