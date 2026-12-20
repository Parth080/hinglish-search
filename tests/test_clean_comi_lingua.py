from experiments.pilot.clean_comi_lingua import (
    CONTEXT_OR_ARTIFACT,
    EN_FIELDS,
    MEDICAL_TERMS,
    ROMAN_FIELDS,
    SENSITIVE_CLAIM,
    majority,
    possible_magnitude_change,
)


def test_requires_two_matching_nonprivate_annotator_translations():
    row = dict(zip(EN_FIELDS, ["Open account", "open  account", "Open it"]))
    row.update(dict(zip(ROMAN_FIELDS, ["account kholo", "account kholo", "khata kholo"])))
    assert majority(row, EN_FIELDS) == "Open account"
    assert majority(row, ROMAN_FIELDS) == "account kholo"
    row[ROMAN_FIELDS[1]] = "dusra alag text"
    assert majority(row, ROMAN_FIELDS) is None
    row[ROMAN_FIELDS[1]] = "user@example.com"
    assert majority(row, ROMAN_FIELDS) is None


def test_flags_sampled_medical_context_and_document_artifacts():
    assert MEDICAL_TERMS.search("healthcare workers will receive precaution doses")
    assert MEDICAL_TERMS.search("tele-consultation for your illness")
    assert MEDICAL_TERMS.search("Ayushman Bharat at AIIMS")
    assert MEDICAL_TERMS.search("Matritva Poshan Yojana")
    assert CONTEXT_OR_ARTIFACT.search("Shukravaar 349.96 KB Press_Release_4.pdf")
    assert CONTEXT_OR_ARTIFACT.search("In this photo they are together")
    assert CONTEXT_OR_ARTIFACT.search("The people are quite upset about this.")
    assert CONTEXT_OR_ARTIFACT.search("Seeing this, the person responded.")
    assert CONTEXT_OR_ARTIFACT.search("Haal hi mein unki film was released.")
    assert SENSITIVE_CLAIM.search("The person filed a civil lawsuit")


def test_holds_potential_magnitude_mistranslations_for_review():
    assert possible_magnitude_change("lakhon log", "millions of people")
    assert possible_magnitude_change("das karod", "one billion")
    assert not possible_magnitude_change("2.5 arab", "2.5 billion")
