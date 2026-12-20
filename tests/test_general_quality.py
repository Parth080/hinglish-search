from experiments.pilot.general_quality import check


def test_flags_added_obligation_and_lost_person_question():
    assert "possible_added_obligation" in check(
        "Who maintains the edict?", "Edict kisko maintain karna chahiye?"
    )
    assert "person_question_may_have_changed" in check(
        "Rudi and Tito are names that what person assumed?",
        "Rudi aur Tito kisi insaan ne kya naam maana?",
    )
    assert "possible_added_obligation" not in check(
        "Who should maintain the edict?", "Edict kisko maintain karna chahiye?"
    )


def test_flags_climate_translated_as_weather():
    assert "climate_may_have_changed_to_weather" in check(
        "What is the climate like in Southeast Asia?", "Southeast Asia ka mausam kaisa hai?"
    )
    assert "climate_may_have_changed_to_weather" not in check(
        "What is the climate like in Southeast Asia?", "Southeast Asia ka climate kaisa hai?"
    )


def test_flags_multiple_orders_and_missing_covering_action_for_review():
    assert "multiple_orders_require_review" in check(
        "Who ordered Ali to order a siege?", "Ali ko siege ka order kisne diya?"
    )
    assert "covering_action_requires_review" in check(
        "What covered the coast?", "coast par kya tha?"
    )
    assert "covering_action_requires_review" not in check(
        "What covered the coast?", "coast kya cover karta tha?"
    )


def test_flags_lost_quantity_and_comparison():
    assert "quantity_qualifier_may_be_missing" in check(
        "A plethora of colleges are within what radius?", "colleges kitne radius mein hain?"
    )
    assert "comparative_may_be_missing" in check(
        "Which roots were more common?", "kaunse roots common the?"
    )
    assert "comparative_may_be_missing" not in check(
        "Which roots were more common?", "kaunse roots zyada common the?"
    )


def test_added_name_check_handles_hyphens_and_hindi_ordinals():
    assert "possible_added_name" not in check(
        "What is another name for the double-axe?", "Double-axe ka doosra naam kya hai?"
    )
    assert "possible_added_name" not in check(
        "When did the first generator start?", "Pehla generator kab start hua?"
    )
    assert "possible_added_name" in check("When did it start?", "Kashmir mein kab shuru hua?")


def test_flags_missing_duration_and_added_how_to():
    assert {"missing_duration", "added_how_to"} <= set(
        check("How long to reopen a case? Woruvi", "Woruvi case kaise aur kab kholein", "Woruvi")
    )


def test_requires_fictional_service_name():
    assert "missing_service" in check("How long? Woruvi", "kitni der tak", "Woruvi")


def test_flags_ambiguous_length_and_access_time():
    assert "length_requires_review" in check(
        "How long can a saved podcast excerpt be? Noluvo",
        "Noluvo par podcast kitni der tak save rehta hai?",
        "Noluvo",
    )


def test_checks_year_and_question_type():
    assert {"missing_when", "missing_number"} <= set(
        check("When did it happen in 2013?", "ye kaise hua tha?")
    )
    assert "access_window_changed_to_latency" in check(
        "How long can I access a transcript? Woravi",
        "Woravi transcript access karne mein kitni der lagti hai?",
        "Woravi",
    )


def test_flags_dropped_book_and_added_fleeing():
    assert "missing_book" in check(
        "What book did Nasser start writing?", "Nasser ne likhna kahan se shuru kiya?"
    )
    assert "possible_added_fleeing" in check(
        "Who did the Dalai Lama ask for help?", "madad ke liye kis se bhaag kar aaye?"
    )


def test_flags_wrong_script_and_changed_proper_name():
    issues = check("Who was the Commander of Air Combat Command?", "हवाई लड़ाई कमांड कौन थे?")
    assert {"non_roman_script", "proper_name_changed_or_missing"} <= set(issues)


def test_hindi_negation_and_qualifiers_survive_rewrite():
    issues = check("क्या पैसे नहीं हैं", "kya hai")
    assert {"missing_negation", "missing_money"} <= set(issues)
    assert "missing_bad_condition" in check("मौसम खराब रहेगा", "mausam kaisa rahega")
    assert "missing_rate" in check("कितनी दर है", "kitni der hai")


def test_flags_answer_and_added_name():
    assert "possible_answer_leak" in check(
        "What is preferable?", "Third rail behtar hai?", answers=["Third rail"]
    )
    assert "possible_added_name" in check(
        "When was it attempted at Bolama?", "British ne Bolama par kab koshish ki?"
    )


def test_flags_wrong_ordinal_but_accepts_conditional_when():
    assert "ordinal_mistranslation" in check("Who came in fourth?", "chaudha (4th) kaun aaya?")
    assert "missing_when" not in check(
        "When trees turn dark, which color?", "jab ped dark ho, kaunsa rang?"
    )


def test_causative_question_is_held_for_review():
    assert "causative_requires_review" in check(
        "Who was responsible for getting BYU acknowledged?", "BYU ko kisne maana?"
    )


def test_what_and_planned_event_changes_are_held():
    assert "what_changed_to_where" in check("What events are held?", "events kahan hote hain?")
    assert "planned_event_requires_review" in check(
        "When was it set to expire?", "ye kab expire hua tha?"
    )
    assert "what_changed_to_when" in check(
        "What do temperatures dip to?", "temperatures kab tak gire?"
    )
